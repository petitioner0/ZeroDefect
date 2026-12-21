using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

internal static class MapTopology
{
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
        ? state.Players[0].Relics.OfType<WingedBoots>().Select(boots => boots.DisplayAmount).DefaultIfEmpty(0).Max() : 0;
}
