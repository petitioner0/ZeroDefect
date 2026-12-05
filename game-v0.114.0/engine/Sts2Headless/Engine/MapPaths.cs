using System.Diagnostics;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

internal sealed record MapPath(int[] NodeTypeIds, int[] RepresentativeNodeIds)
{
    public int NextNodeId => RepresentativeNodeIds[0];
}

internal sealed record MapPathPlan(int MaxLength, int RawCount, int ElapsedMicroseconds, int FreeTravelUses,
    IReadOnlyList<MapPath> Paths);

internal sealed record MapPathNode(int Id, int TypeId, int Layer, int[] Children, int[] FreeTravelChildren);

internal static class MapPaths
{
    public const int DefaultMaxLength = 32;

    public static int NodeId(MapPoint point) => (point.coord.row << 16) | (point.coord.col & 0xffff);

    public static IEnumerable<MapPoint> Points(ActMap map)
    {
        var points = map.GetAllMapPoints().Append(map.StartingMapPoint).Append(map.BossMapPoint);
        if (map.SecondBossMapPoint is { } second) points = points.Append(second);
        return points.Distinct().OrderBy(p => p.coord.row).ThenBy(p => p.coord.col);
    }

    public static IEnumerable<MapPoint> Children(ActMap map, MapPoint point) =>
        ForcedNext(map, point.coord) is { } forced ? [forced] : point.Children;

    // These transitions are also special-cased by the game's map travel screen.
    public static MapPoint? ForcedNext(ActMap map, MapCoord coord)
    {
        if (coord == map.BossMapPoint.coord && map.SecondBossMapPoint is { } second) return second;
        return coord.row == map.GetRowCount() - 1 ? map.BossMapPoint : null;
    }

    public static int FreeTravelUses(RunState state) => Hook.ShouldAllowFreeTravel(state)
        ? state.Players[0].Relics.OfType<WingedBoots>().Max(boots => boots.DisplayAmount) : 0;

    public static MapPathPlan Plan(RunState state, IReadOnlyList<MapPoint> next, int maxLength)
    {
        var map = state.Map;
        int freeUses = FreeTravelUses(state);
        var nodes = Points(map).Select(point =>
        {
            int[] children = Children(map, point).Select(NodeId).ToArray();
            int[] freeChildren = freeUses > 0 && ForcedNext(map, point.coord) == null && point.PointType != MapPointType.Boss
                ? map.GetPointsInRow(point.coord.row + 1).Select(NodeId).Except(children).ToArray() : [];
            return new MapPathNode(NodeId(point), Vocab.Id(Vocab.MapNode(point.PointType.ToString())),
                point.coord.row, children, freeChildren);
        }).ToDictionary(node => node.Id);

        int? currentId = state.CurrentMapPoint is { } current ? NodeId(current) : null;
        int bossId = NodeId(map.SecondBossMapPoint ?? map.BossMapPoint);
        return Enumerate(nodes, currentId, next.Select(NodeId), bossId, freeUses, maxLength);
    }

    internal static MapPathPlan Enumerate(IReadOnlyDictionary<int, MapPathNode> nodes, int? currentId,
        IEnumerable<int> next, int bossId, int freeUses, int maxLength)
    {
        var timer = Stopwatch.StartNew();
        var paths = new List<MapPath>();
        var keys = new HashSet<(int Next, string Types)>();
        var nodeIds = new List<int>();
        var typeIds = new List<int>();
        int rawCount = 0;
        var edges = nodes.Values.ToDictionary(node => node.Id, node => node.Children
            .Select(id => (Id: id, Cost: 0)).Concat(node.FreeTravelChildren.Select(id => (Id: id, Cost: 1)))
            .OrderBy(edge => edge.Id).ToArray());
        foreach (var (from, successors) in edges)
            foreach (var (child, _) in successors)
                if (nodes[child].Layer != nodes[from].Layer + 1)
                    throw new InvalidOperationException($"地图连线 {from} → {child} 未前往下一层");

        foreach (int id in next.Order())
        {
            int remaining = freeUses;
            if (currentId is int from)
            {
                var edge = edges[from].SingleOrDefault(edge => edge.Id == id, (Id: id, Cost: freeUses + 1));
                remaining -= edge.Cost;
                if (remaining < 0)
                    throw new InvalidOperationException($"地图当前合法节点 {id} 不是 DAG 中可走的后继");
            }
            Visit(id, remaining);
        }

        return new(maxLength, rawCount, checked((int)timer.Elapsed.TotalMicroseconds), freeUses, paths);

        void Visit(int id, int remaining)
        {
            var node = nodes[id];
            nodeIds.Add(id);
            typeIds.Add(node.TypeId);
            if (id == bossId)
            {
                if (nodeIds.Count > maxLength)
                    throw new InvalidOperationException($"地图完整路径长度 {nodeIds.Count} 超出 map_path_max_length={maxLength}");
                checked { rawCount++; }
                if (keys.Add((nodeIds[0], string.Join(',', typeIds))))
                    paths.Add(new(typeIds.ToArray(), nodeIds.ToArray()));
            }
            else
            {
                foreach (var (child, cost) in edges[id])
                    if (remaining >= cost) Visit(child, remaining - cost);
            }
            nodeIds.RemoveAt(nodeIds.Count - 1);
            typeIds.RemoveAt(typeIds.Count - 1);
        }
    }
}
