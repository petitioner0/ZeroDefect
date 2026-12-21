using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Enchantments;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Monsters;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using System.Reflection;
using System.Text.RegularExpressions;
using ByrdpipRelic = MegaCrit.Sts2.Core.Models.Relics.Byrdpip;

namespace Sts2Headless;

public sealed partial class Observation
{
    public const int FirstPublicFormat = 30, FormatVersion = 32;
    public static bool UsesPublicFormat => (FormatOverride ?? FormatVersion) >= FirstPublicFormat;
    static bool UsesPolicyFields => (FormatOverride ?? FormatVersion) >= FormatVersion;
    bool _public;

    readonly record struct ActionCandidate(ActionKind Kind, int Source, int Target, int ContentId,
        float Parameter0, float Parameter1, float Parameter2);

    // Encode directly from observed state. Legacy previews are never evaluated on this path.
    void EncodePublic(RunSession run, Decision d, bool labels)
    {
        _public = true;
        var state = RunSession.State;
        var player = state.Players[0];
        var combat = CombatManager.Instance.IsInProgress ? player.PlayerCombatState : null;
        var bossHealth = run.ObserveAct2BossHealth(state, d.Kind, combat != null);
        int freeUses = UsesPolicyFields && !run.CombatOnly && state.Map != null ? MapTopology.FreeTravelUses(state) : 0;
        EncodeResources(state, player, combat, bossHealth, freeUses);
        if (combat != null) EncodeCombat(player, combat);
        else EncodeCreature(player.Creature, player);

        var currentEvent = d.Kind == DecisionKind.Event ? RunManager.Instance.EventSynchronizer.GetLocalEvent() : null;
        bool ancientRelicOffer = UsesPolicyFields && currentEvent is AncientEventModel
            && d.Choices.Any(c => c.Kind == ActionKind.EventOption && c.A is EventOption { IsProceed: false, Relic: not null });
        if (!run.CombatOnly && state.Map is { } map)
        {
            EncodeMap(state, d, combat == null);
            if (UsesPolicyFields && (d.Kind == DecisionKind.Map || ancientRelicOffer))
            {
                int bossNodeId = MapTopology.NodeId(map.SecondBossMapPoint ?? map.BossMapPoint);
                if (ancientRelicOffer)
                {
                    Header[18] = 1;
                    Header[19] = bossNodeId;
                    Header[20] = freeUses;
                }
                else _mapTravel = (bossNodeId, freeUses);
            }
        }
        if (d.Kind == DecisionKind.CardSelect && run.Selecting is { } selection)
            EncodeSelection(selection, run.SelectedIndices, d);
        if (d.Kind == DecisionKind.Minigame && FakeScreens.CrystalSphere is { } sphere)
            EncodeSphere(sphere);
        if (currentEvent != null)
            foreach (var option in currentEvent.CurrentOptions.Where(o => o.IsLocked)) PublicRef(option);
        foreach (var (obj, zone, price) in d.Shown) PublicRef(obj, zone, price);
        foreach (var (obj, price) in d.Locked) PublicRef(obj, Zone.Offer, price);
        if (UsesPolicyFields)
            foreach (var (card, group) in d.RewardCardGroups)
                TI[_index[card] * TokInts + 3] = PublicRef(group);

        foreach (var choice in d.Choices)
        {
            float price = choice.Kind == ActionKind.Buy ? choice.F0 : 0;
            var candidate = new ActionCandidate(choice.Kind, PublicRef(choice.A, price: price),
                PublicRef(choice.Kind == ActionKind.SelectCard ? null : choice.B), Vocab.Id(choice.Key),
                choice.F0, choice.F1, choice.F2);
            CI.AddRange([(int)candidate.Kind, candidate.Source, candidate.Target, candidate.ContentId, 0]);
            CF.AddRange([candidate.Parameter0, candidate.Parameter1, candidate.Parameter2]);
            if (labels) Labels.Add(choice.Label);
        }

        Header[0] = FormatOverride ?? FormatVersion; Header[1] = (int)d.Kind; Header[2] = NumTokens; Header[3] = NumCands;
        Header[4] = d.Kind == DecisionKind.GameOver ? 1 : 0; Header[5] = run.IsVictory ? 1 : 0;
        Header[6] = state.CurrentActIndex; Header[7] = state.TotalFloor;
        Header[8] = player.Creature.CurrentHp; Header[9] = player.Creature.MaxHp; Header[10] = player.Gold;
        Header[11] = combat != null ? 1 : 0; Header[12] = UiFlows.CombatsWon; Header[13] = run.Steps;
        Header[14] = Vocab.Missing.Count; Header[15] = d.Kind == DecisionKind.Stuck ? 1 : 0;
        if (!run.CombatOnly)
        {
            Header[16] = Vocab.Id(state.Act.BossEncounter);
            // The second boss is shown on the current act map when present.
            if (state.Map?.SecondBossMapPoint != null) Header[17] = Vocab.Id(state.Act.SecondBossEncounter);
        }
        else if (combat != null && state.CurrentRoom is CombatRoom { RoomType: RoomType.Boss } boss)
        {
            Header[16] = Vocab.Id(boss.Encounter);
        }
    }

    void EncodeResources(RunState state, Player player, PlayerCombatState? combat, (int Remaining, int StartingMax)? bossHealth, int freeUses)
    {
        Begin();
        _f[0] = state.CurrentActIndex; _f[1] = state.TotalFloor; _f[2] = state.AscensionLevel;
        _f[3] = player.Gold; _f[4] = player.Creature.CurrentHp; _f[5] = player.Creature.MaxHp;
        if (combat != null)
        {
            _f[6] = combat.Energy; _f[7] = combat.MaxEnergy; _f[8] = combat.Stars;
            _f[9] = combat.TurnNumber; _f[10] = combat.OrbQueue.Capacity;
            _f[13] = 1; _f[15] = combat.Arrows.Count; _f[16] = combat.AvailableArrowCount;
        }
        _f[11] = player.PotionSlots.Count; _f[12] = player.Deck.Cards.Count;
        _f[14] = (int)(state.CurrentRoom?.RoomType ?? 0);
        if (bossHealth is { } hp)
        {
            _f[17] = hp.Remaining;
            _f[18] = hp.StartingMax;
        }
        _f[19] = freeUses;
        Emit(null, TokenKind.Global, Vocab.Id(player.Character), Zone.None, -1, Vocab.Id(state.Act));
        foreach (var card in player.Deck.Cards) EncodeCard(card, Zone.Deck);
        foreach (var relic in player.Relics) EncodeRelic(relic, Zone.Ally, 0);
        for (int slot = 0; slot < player.PotionSlots.Count; slot++)
            if (player.PotionSlots[slot] is { } potion) EncodePotion(potion, Zone.Ally, slot, 0);
    }

    void EncodeCombat(Player player, PlayerCombatState combat)
    {
        var state = player.Creature.CombatState!;
        foreach (var creature in state.Creatures) EncodeCreature(creature, player);
        int owner = _index[player.Creature];
        if (PlayedWah(player)) EncodeAttachedState("MELODY:WAH", owner);
        if (PlayedCho(player)) EncodeAttachedState("MELODY:CHO", owner);
        if (PlayedKi(player)) EncodeAttachedState("MELODY:KI", owner);
        for (int slot = 0; slot < combat.OrbQueue.Orbs.Count; slot++)
        {
            var orb = combat.OrbQueue.Orbs[slot];
            Begin();
            _f[0] = slot; _f[1] = (float)orb.PassiveVal; _f[2] = (float)orb.EvokeVal;
            Emit(orb, TokenKind.Orb, Vocab.Id(orb), Zone.Ally, owner, 0);
        }
        foreach (var card in combat.Hand.Cards) EncodeCard(card, Zone.Hand);
        var draw = combat.DrawPile.Cards;
        int known = DrawTop.Known(combat.DrawPile);
        for (int i = 0; i < known; i++) EncodeCard(draw[i], Zone.Draw, knownPosition: i + 1);
        // Sort by the complete public card state. Ties have identical encoded rows.
        foreach (var card in draw.Skip(known).Select(c => (Card: c, State: ReadCard(c, Zone.Draw)))
                     .OrderBy(c => c.State.SortKey))
            EmitCard(card.Card, card.State, Zone.Draw, 0, 0, TokenKind.Card);
        foreach (var card in combat.DiscardPile.Cards) EncodeCard(card, Zone.Discard);
        foreach (var card in combat.ExhaustPile.Cards) EncodeCard(card, Zone.Exhaust);
        foreach (var card in combat.PlayPile.Cards) EncodeCard(card, Zone.Play);
    }

    int EncodeCreature(Creature creature, Player player)
    {
        bool ally = creature.Side == player.Creature.Side;
        Zone zone = ally ? Zone.Ally : Zone.Enemy;
        bool reviving = Reviving29(creature);
        Begin();
        bool showHp = creature.HpDisplay != HpDisplay.InfiniteWithoutNumbers;
        _f[0] = showHp ? creature.CurrentHp : 0; _f[1] = showHp ? creature.MaxHp : 0;
        _f[2] = creature.Block; _f[3] = creature.IsAlive ? 1 : 0;
        _f[4] = creature.CombatState != null && IsHittableM(creature) ? 1 : 0;
        _f[5] = creature.IsPlayer ? 1 : 0; _f[6] = reviving ? 1 : 0; _f[7] = showHp ? 1 : 0;
        if (creature.Monster is TestSubject subject && TestSubjectRespawns?.GetValue(subject) is int phase)
        {
            _f[8] = phase;
            if (UsesPolicyFields) _f[9] = 1;
        }
        int owner = Emit(creature, TokenKind.Creature,
            Vocab.Id(creature.Monster as AbstractModel ?? creature.Player?.Character), zone, -1, 0);
        foreach (var power in creature.Powers)
        {
            if (!power.IsVisible) continue;
            Begin();
            _f[0] = power.Amount; _f[2] = power.DisplayAmount;
            if (power is SurroundedPower surrounded) _f[8] = surrounded.Facing == SurroundedPower.Direction.Left ? 1 : 2;
            if (power is ImpaledPower impaled) { _f[9] = impaled.Arrows.Count; _f[10] = impaled.HitCounter; }
            Emit(power, TokenKind.Power, Vocab.Id(power), zone, owner, 0);
        }
        // GetSingleDamage is the game's value for the intent already on screen.
        if (!ally && (creature.IsAlive || reviving) && creature.Monster?.NextMove is { } move)
        {
            foreach (var intent in move.Intents)
            {
                Begin();
                if (intent is AttackIntent attack && creature.CombatState is { } combat)
                {
                    _f[0] = attack.GetSingleDamage(combat.PlayerCreatures, creature);
                    _f[1] = attack.Repeats;
                }
                if (intent is StatusIntent status) _f[2] = status.CardCount;
                Emit(null, TokenKind.Move, Vocab.Id(Vocab.Intent(intent.IntentType.ToString())), zone, owner, 0);
            }
        }
        return owner;
    }

    void EncodeAttachedState(string key, int owner)
    {
        Begin(); _f[0] = 1;
        Emit(null, TokenKind.Power, Vocab.Id(key), Zone.Ally, owner, 0);
    }

    static readonly FieldInfo? ClawGrowth = typeof(Claw).GetField("_extraDamageFromClawPlays", BindingFlags.Instance | BindingFlags.NonPublic);
    static readonly FieldInfo? RampageGrowth = typeof(Rampage).GetField("_extraDamageFromPlays", BindingFlags.Instance | BindingFlags.NonPublic);
    static readonly FieldInfo? MaulGrowth = typeof(Maul).GetField("_extraDamageFromMaulPlays", BindingFlags.Instance | BindingFlags.NonPublic);

    readonly record struct PublicCard(int ContentId, int Energy, bool EnergyX, int Stars, bool StarsX, int Upgrade,
        bool TemporaryRetain, bool TemporarySly, int EnchantmentId, int EnchantmentAmount, bool EnchantmentDisabled,
        int AfflictionId, int AfflictionAmount, int Replay, int TinkerType, int TinkerRider, float TinkerA, float TinkerB,
        bool ExhaustOnPlay, float Growth, bool DeckBacked, int ExtraReplay)
    {
        public (int, int, int, int, bool, int, bool, bool, bool, int, int, bool, int, int, int, float, float, int, bool, float, bool, int) SortKey =>
            (ContentId, Upgrade, EnchantmentId, Energy, EnergyX, Stars, StarsX, TemporaryRetain, TemporarySly,
             EnchantmentAmount, AfflictionId, EnchantmentDisabled, AfflictionAmount, TinkerType, TinkerRider, TinkerA, TinkerB,
             Replay, ExhaustOnPlay, Growth, DeckBacked, ExtraReplay);
    }

    static PublicCard ReadCard(CardModel card, Zone zone)
    {
        bool energyX = card.EnergyCost.CostsX, starsX = card.HasStarCostX;
        int energy = energyX ? 0 : zone == Zone.Hand ? CostAll(card) : card.EnergyCost.GetWithModifiers(CostModifiers.Local);
        int stars = starsX ? 0 : zone == Zone.Hand ? StarCost(card) : card.CurrentStarCost;
        int type = 0, rider = 0;
        float a = 0, b = 0;
        if (card is MadScience science)
        {
            type = Vocab.Id("TINKER:TYPE." + science.TinkerTimeType.ToString().ToUpperInvariant());
            if (science.TinkerTimeRider != MegaCrit.Sts2.Core.Models.Events.TinkerTime.RiderEffect.None)
                rider = Vocab.Id("TINKER:RIDER." + science.TinkerTimeRider.ToString().ToUpperInvariant());
            (a, b) = TinkerValues(science);
        }
        float growth = card switch
        {
            GeneticAlgorithm genetic => genetic.IncreasedBlock,
            Claw when ClawGrowth?.GetValue(card) is decimal damage => (float)damage,
            Rampage when RampageGrowth?.GetValue(card) is decimal damage => (float)damage,
            Maul when MaulGrowth?.GetValue(card) is decimal damage => (float)damage,
            SovereignBlade when card.DynamicVars.TryGetValue("Damage", out var damage) => (float)damage.BaseValue,
            _ => 0,
        };
        return new(Vocab.Id(card), energy, energyX, stars, starsX, card.CurrentUpgradeLevel,
            SingleTurnRetain?.Invoke(card) == true, SingleTurnSly?.Invoke(card) == true,
            Vocab.Id(card.Enchantment), card.Enchantment?.Amount ?? 0, card.Enchantment?.Status == EnchantmentStatus.Disabled,
            Vocab.Id(card.Affliction), card.Affliction?.Amount ?? 0, card.GetEnchantedReplayCount(), type, rider, a, b,
            card.ExhaustOnNextPlay, growth, card.DeckVersion != null, card.ExtraReplayThisTurn);
    }

    int EncodeCard(CardModel card, Zone zone, float price = 0, int knownPosition = 0, TokenKind kind = TokenKind.Card) =>
        EmitCard(card, ReadCard(card, zone), zone, price, knownPosition, kind);

    int EmitCard(CardModel card, PublicCard state, Zone zone, float price, int knownPosition, TokenKind kind)
    {
        Begin();
        _f[0] = state.Energy; _f[1] = state.EnergyX ? 1 : 0; _f[2] = state.Stars; _f[3] = state.Upgrade;
        _f[4] = state.StarsX ? 1 : 0; _f[5] = state.TemporaryRetain ? 1 : 0; _f[6] = state.TemporarySly ? 1 : 0;
        _f[7] = state.ExhaustOnPlay ? 1 : 0; _f[8] = state.Growth; _f[12] = state.ExtraReplay;
        _f[9] = state.EnchantmentDisabled ? 1 : 0; _f[10] = knownPosition; _f[11] = state.Replay;
        _f[13] = state.EnchantmentAmount; _f[14] = price; _f[15] = state.DeckBacked ? 1 : 0;
        int owner = Emit(kind == TokenKind.Card ? card : null, kind, state.ContentId, zone, -1, state.EnchantmentId);
        if (state.AfflictionId != 0)
        {
            Begin(); _f[0] = state.AfflictionAmount;
            Emit(null, TokenKind.Power, state.AfflictionId, zone, owner, 0);
        }
        if (state.TinkerType != 0)
        {
            Begin(); _f[0] = state.TinkerA; _f[1] = state.TinkerB;
            Emit(null, TokenKind.Power, state.TinkerType, zone, owner, state.TinkerRider);
        }
        return owner;
    }

    int EncodeRelic(RelicModel relic, Zone zone, float price)
    {
        Begin();
        _f[0] = relic.ShowCounter ? relic.DisplayAmount : 0; _f[1] = relic.ShowCounter ? 1 : 0;
        _f[2] = relic.IsUsedUp ? 1 : 0; _f[3] = relic.IsWax ? 1 : 0;
        _f[4] = relic.IsMelted || relic.Status == RelicStatus.Disabled ? 1 : 0;
        _f[5] = relic.Status == RelicStatus.Active ? 1 : 0; _f[10] = price;
        // These display counters derive from relic state saved across rooms in v0.114.0.
        if (UsesPolicyFields && relic.ShowCounter && relic is (
            BoneTea or BookOfFiveRings or ByrdpipRelic or EmberTea or FakeHappyFlower or FishingRod or
            GalacticDust or Girya or HappyFlower or IronClub or JossPaper or LastingCandy or Nunchaku or
            PaelsTooth or PaelsWing or Pendulum or PenNib or PollinousCore or PumpkinCandle or
            SilverCrucible or SwordOfStone or ToyBox or TuningFork or WingedBoots or WongosMysteryTicket))
            _f[6] = 1;
        if (relic is MegaCrit.Sts2.Core.Models.Relics.Wuppy wuppy) { _f[8] = wuppy.CurrentHp; _f[9] = wuppy.MaxHp; }
        return Emit(relic, TokenKind.Relic, Vocab.Id(relic), zone, -1, 0);
    }

    int EncodePotion(PotionModel potion, Zone zone, int slot, float price)
    {
        Begin(); _f[0] = slot; _f[2] = price;
        return Emit(potion, TokenKind.Potion, Vocab.Id(potion), zone, -1, 0);
    }

    void EncodeMap(RunState state, Decision d, bool outsideCombat)
    {
        var map = state.Map;
        var visited = state.VisitedMapCoords.ToHashSet();
        var selectable = (d.Kind == DecisionKind.Map
            ? d.Choices.Where(c => c.Kind == ActionKind.MapMove).Select(c => c.A).OfType<MapPoint>()
            : outsideCombat && d.Kind is not (DecisionKind.GameOver or DecisionKind.Stuck)
                ? RunSessionMap.Travelable(state) : []).ToHashSet();
        foreach (var point in MapTopology.Points(map))
        {
            Begin();
            _f[0] = point.coord.row; _f[1] = point.coord.col; _f[2] = visited.Contains(point.coord) ? 1 : 0;
            _f[3] = selectable.Contains(point) ? 1 : 0; _f[4] = state.CurrentMapCoord == point.coord ? 1 : 0;
            var children = UsesPolicyFields ? MapTopology.Children(map, point) : point.Children;
            var ordered = children.OrderBy(p => p.coord.row).ThenBy(p => p.coord.col).ToArray();
            _f[5] = ordered.Length;
            int col = 6;
            foreach (var child in ordered)
            {
                _f[col++] = child.coord.row; _f[col++] = child.coord.col;
            }
            int id = Vocab.Id(Vocab.MapNode(point.PointType.ToString()));
            int quest = point.Quests.Count > 0 ? Vocab.Id(point.Quests[0]) : 0;
            int owner = Emit(point, TokenKind.MapNode, id, Zone.None, -1, quest);
            foreach (var additionalQuest in point.Quests.Skip(1))
            {
                Begin();
                Emit(null, TokenKind.Power, Vocab.Id(additionalQuest), Zone.None, owner, 0);
            }
        }
    }

    void EncodeSelection(PendingCardChoice selection, IReadOnlyList<int> selected, Decision d)
    {
        Begin();
        int max = Math.Min(selection.Max, selection.Options.Count);
        var info = selection.Info;
        int min = info?.Method == "FromDeckForUpgrade" ? Math.Max(selection.Min, 1) : selection.Min;
        _f[7] = Math.Min(min, max); _f[8] = max; _f[9] = selected.Count;
        _f[10] = d.Choices.Any(c => c.Kind == ActionKind.Leave) ? 1 : 0; _f[11] = selection.Options.Count;
        int source = Vocab.Id(info?.Source ?? AgentCardSelector.UsingPotion);
        if (source == 0 && info?.PromptKey is { } key && key.EndsWith(".selectionScreenPrompt"))
            source = Vocab.Id(PromptOwner(info.PromptTable!, key[..^".selectionScreenPrompt".Length]));
        int prompt = info?.PromptTable == "card_selection" ? Vocab.IdQuiet("PROMPT:" + info.PromptKey) : 0;
        int owner = Emit(null, TokenKind.SelectPrompt, source, Zone.None, -1, Vocab.Id(info?.Enchantment));
        if (prompt != 0)
        {
            Begin();
            Emit(null, TokenKind.Power, prompt, Zone.None, owner, 0);
        }
        foreach (int i in selected) EncodeCard(selection.Options[i], Zone.Offer, kind: TokenKind.SelectedCard);
    }

    void EncodeSphere(CrystalSphereMinigame sphere)
    {
        Begin(); _f[0] = sphere.GridSize.X; _f[1] = sphere.GridSize.Y; _f[2] = sphere.DivinationCount;
        Emit(null, TokenKind.Option, Vocab.Id("EVENT.CRYSTAL_SPHERE"), Zone.None, -1, 0);
        for (int x = 0; x < sphere.GridSize.X; x++)
        for (int y = 0; y < sphere.GridSize.Y; y++)
        {
            var cell = sphere.cells[x, y];
            if (cell.IsHidden) continue;
            Begin(); _f[0] = x; _f[1] = y; _f[15] = sphere.DivinationCount;
            int id = 0;
            if (cell.Item is { } item)
            {
                id = Vocab.Id("SPHERE:" + SphereCategory(item));
                _f[2] = 1; _f[3] = x - item.Position.X; _f[4] = y - item.Position.Y;
                _f[5] = item.Size.X; _f[6] = item.Size.Y;
            }
            Emit(null, TokenKind.SphereCell, id, Zone.None, -1, 0);
        }
    }

    int EncodeEventOption(EventOption option)
    {
        Begin(); _f[0] = option.IsLocked ? 1 : 0; _f[1] = option.IsProceed ? 1 : 0;
        int col = 2;
        var vars = new Dictionary<string, object>();
        if (RunManager.Instance.EventSynchronizer.GetLocalEvent() is { } currentEvent)
            foreach (var v in currentEvent.DynamicVars.Values) vars[v.Name] = v;
        foreach (var (key, value) in option.Title.Variables) vars[key] = value;
        foreach (var (key, value) in option.Description.Variables) vars[key] = value;
        // Only encode quantities cited by the displayed title or description. Text stays in the UI.
        string template = option.Title.GetRawText() + "\n" + option.Description.GetRawText();
        var referenced = Regex.Matches(template, @"\{([A-Za-z_]\w*)").Select(m => m.Groups[1].Value)
            .Distinct().Order(StringComparer.Ordinal);
        List<(string Key, float Value)> parameters = [];
        foreach (string key in referenced)
        {
            if (key == "EntrantNumber" || !vars.TryGetValue(key, out object? value)) continue;
            float? number = value switch
            {
                DynamicVar v => (float)v.BaseValue,
                int i => i, decimal m => (float)m, bool b => b ? 1 : 0, _ => null,
            };
            if (number is not { } n) continue;
            if (col < 12) _f[col++] = n;
            if (UsesPolicyFields) parameters.Add((key, n));
        }
        int owner = Emit(option, TokenKind.Option, Vocab.IdQuiet(Vocab.EventOption(option.TextKey)), Zone.Offer, -1, Vocab.Id(option.Relic));
        foreach (var (key, value) in parameters)
        {
            Begin(); _f[0] = value;
            Emit(null, TokenKind.EventParameter, Vocab.Id("EVENTPARAM:" + key), Zone.Offer, owner, 0);
        }
        foreach (var relic in (option.HoverTips ?? []).OfType<MegaCrit.Sts2.Core.HoverTips.HoverTip>()
                     .Select(t => t.CanonicalModel).OfType<RelicModel>().Distinct())
        {
            if (relic == option.Relic) continue;
            Begin();
            Emit(null, TokenKind.Power, Vocab.Id(relic), Zone.Offer, owner, 0);
        }
        return owner;
    }

    int PublicRef(object? obj, Zone zone = Zone.Offer, float price = 0)
    {
        if (obj == null) return -1;
        if (_index.TryGetValue(obj, out int existing)) return existing;
        switch (obj)
        {
            case CardModel card: return EncodeCard(card, zone, price);
            case PotionModel potion: return EncodePotion(potion, zone, -1, price);
            case RelicModel relic: return EncodeRelic(relic, zone, price);
            case Creature creature: return EncodeCreature(creature, RunSession.State.Players[0]);
            case EventOption option: return EncodeEventOption(option);
            case RestSiteOption rest: return AddPublicOption(obj, Vocab.Rest(rest.OptionId), zone);
            case MerchantCardRemovalEntry: return AddPublicOption(obj, Vocab.ShopRemoval, zone, price);
            case GoldReward gold: return AddPublicOption(obj, Vocab.Reward(nameof(GoldReward)), zone, gold.Amount);
            case PotionReward { Potion: { } potion }: return _index[obj] = PublicRef(potion, zone);
            case RelicReward { Relic: { } relic }: return _index[obj] = PublicRef(relic, zone);
            case SpecialCardReward reward when SpecialCard29(reward) is { } card: return _index[obj] = PublicRef(card, zone);
            case CardReward cardReward:
                return AddPublicOption(obj, Vocab.Reward(nameof(CardReward)),
                    RewardZone(RewardsFlow.Pending?.Set ?? RewardsFlow.ActiveSet, cardReward));
            case Reward reward: return AddPublicOption(obj, Vocab.Reward(reward.GetType().Name), zone);
            case AbstractModel model:
                Begin();
                return Emit(obj, TokenKind.Option, Vocab.Id(model), zone, -1, 0);
            default: return AddPublicOption(obj, "OBJ:" + obj.GetType().Name, zone);
        }
    }

    int AddPublicOption(object obj, string key, Zone zone, float amount = 0)
    {
        Begin(); _f[0] = amount;
        return Emit(obj, TokenKind.Option, Vocab.Id(key), zone, -1, 0);
    }
}
