//! The additions to the UDUNITS-2 database (`table.rs`, generated).
//! They are exact definitions where UDUNITS rounds, the usual symbols of CGS, US and imperial
//! units, and a few units that UDUNITS lacks.
//! The added symbols also take SI prefixes (`kG`, `cP`, `mJy`).
//!
//! - **Exact values.** UDUNITS gives many customary units to 7 digits, such as the US gallon
//!   as 3.785412 L.
//!   This crate defines them from their legal definitions (231 in³), so conversions keep the
//!   exact scales of annoray.
//!   The sources are NIST SP 811 (2008), NIST Handbook 44 (2024) Appendix C, and the exact
//!   speed of light for the Gaussian units.
//! - **US survey foot.** Since 2023, NIST bases the fathom, chain, rod and furlong on the
//!   international foot.
//!   The survey-foot units keep their own names, such as `US_survey_foot`.
//! - **CGS electromagnetic units** are mapped onto SI quantities by their standard
//!   correspondence (1 G = 1e-4 T, 1 statC = 1/2997924580 C, 1 Oe = 1000/4π A/m), as UDUNITS
//!   and astropy map them.
//!   The units convert, but equations in Gaussian form still differ from their SI form by
//!   factors of 4π and c.
//! - **Symbols that would otherwise parse as other units** are given their usual meaning.
//!   The symbol `nmi` is the nautical mile, not a nanomile.
//!   The symbols `mph` and `kph` are miles per hour and kilometres per hour, not milliphot and
//!   kilophot.
//!   The symbol `oz` is the avoirdupois ounce.
//!   UDUNITS defines it as the US fluid ounce, which keeps the symbols `fl_oz` and `floz`.
//! - **Symbols that UDUNITS lacks but astropy, FITS and optics files use** are added.
//!   The symbol `deg` is the arc degree, which UDUNITS spells `degree`, `arcdeg` or `°`.
//!   The units `arcmin` and `arcsec` become symbols, which UDUNITS has only as names, so they
//!   take SI prefixes (`marcsec`).
//!   The symbols `mas`, and `uas` or `µas`, are the milliarcsecond and the microarcsecond.
//!   The symbol `AA` is the ångström.
//! - **Physical constants** take the exact values of the 2019 SI, or the values of CODATA 2022
//!   where they are not exact.
//!   UDUNITS predates the 2019 SI, and its electronvolt is that of CODATA 1986.
//!   The parsec and the light year follow from the exact astronomical unit and the Julian year
//!   (IAU).
//! - **`TECU`**, the total electron content unit (10¹⁶ electrons per m²), is built in.
//!   It therefore crosses between extension modules without a definition in each.
//! - **Photons** count as `count` does, so `photons cm-2 s-1` is a flux.
//!   The symbol `ph` remains the phot of UDUNITS (10⁴ lx), and does not mean a photon as it
//!   does in astropy.
//! - **Units kept as UDUNITS defines them**, because CF data use them, are left unchanged.
//!   The symbols `gal` and `Gal` are the galileo (gravity anomalies in `mGal` or `mgal`), not
//!   the gallon (`gallon`, `US_gallon`, `UK_gallon`).
//!   The symbol `pt` is the US liquid pint.

use crate::registry::{Def, UnitEntry};

/// An amendment to a UDUNITS unit, found by any of its names or symbols.
/// It holds an exact definition, and names and symbols added to the unit.
/// The names and symbols given here are taken from any other unit that had them.
pub(crate) struct Amend {
    /// A name or symbol of the UDUNITS unit.
    pub(crate) unit: &'static str,
    /// A new definition, where the definition of UDUNITS is rounded or outdated.
    pub(crate) def: Option<&'static str>,
    /// The names added, which are case-insensitive.
    pub(crate) names: &'static [&'static str],
    /// The symbols added, which are case-sensitive and take SI prefixes.
    pub(crate) symbols: &'static [&'static str],
}

const fn amend(
    unit: &'static str,
    def: Option<&'static str>,
    names: &'static [&'static str],
    symbols: &'static [&'static str],
) -> Amend {
    Amend {
        unit,
        def,
        names,
        symbols,
    }
}

pub(crate) static AMENDMENTS: &[Amend] = &[
    // ----- CGS -----
    amend("dyne", None, &[], &["dyn"]),
    amend("gauss", None, &[], &["G"]),
    amend("maxwell", None, &[], &["Mx"]),
    amend("poise", None, &[], &["P"]),
    amend("barye", None, &[], &["Ba"]),
    amend("oersted", Some("250/pi A/m"), &[], &[]),
    amend("abampere", None, &[], &["abA"]),
    amend("biot", None, &[], &["Bi"]),
    amend("abvolt", None, &[], &["abV"]),
    amend("abohm", None, &[], &["abΩ"]),
    // Gaussian electrostatic units, exact through c = 299 792 458 m/s.
    amend(
        "statcoulomb",
        Some("C/2997924580"),
        &["franklin", "franklins"],
        &["statC", "Fr", "esu"],
    ),
    amend("statampere", Some("statcoulomb/s"), &[], &["statA"]),
    amend("statvolt", Some("299.792458 V"), &[], &["statV"]),
    amend("statohm", Some("statvolt/statampere"), &[], &["statΩ"]),
    amend("statfarad", Some("statcoulomb/statvolt"), &[], &["statF"]),
    amend("stathenry", Some("statohm s"), &[], &["statH"]),
    amend("statmho", Some("1/statohm"), &[], &[]),
    // ----- US customary and imperial -----
    amend("nautical_mile", None, &[], &["nmi"]),
    amend("avoirdupois_pound", None, &[], &["lbm"]),
    amend(
        "avoirdupois_ounce",
        Some("avoirdupois_pound/16"),
        &["ounce", "ounces"],
        &["oz"],
    ),
    amend("troy_ounce", Some("31.1034768 g"), &[], &["ozt"]),
    amend("troy_pound", Some("12 troy_ounce"), &[], &[]),
    amend(
        "long_hundredweight",
        Some("112 avoirdupois_pound"),
        &[],
        &[],
    ),
    amend(
        "short_hundredweight",
        Some("100 avoirdupois_pound"),
        &[],
        &[],
    ),
    amend(
        "force_ounce",
        Some("avoirdupois_ounce 9.80665 m s-2"),
        &[],
        &[],
    ),
    amend("poundal", Some("avoirdupois_pound foot s-2"), &[], &[]),
    amend(
        "US_liquid_gallon",
        Some("231 in^3"),
        &["US_gallon", "US_gallons"],
        &[],
    ),
    amend("US_liquid_quart", None, &["US_quart", "US_quarts"], &["qt"]),
    amend("US_liquid_pint", None, &["US_pint", "US_pints"], &[]),
    amend("US_fluid_ounce", None, &[], &["fl_oz"]),
    amend("US_dry_gallon", Some("268.8025 in^3"), &[], &[]),
    amend("bushel", Some("2150.42 in^3"), &[], &[]),
    amend(
        "UK_liquid_gallon",
        None,
        &[
            "UK_gallon",
            "UK_gallons",
            "imperial_gallon",
            "imperial_gallons",
        ],
        &[],
    ),
    amend(
        "UK_liquid_quart",
        None,
        &["UK_quart", "UK_quarts", "imperial_quart", "imperial_quarts"],
        &[],
    ),
    amend(
        "UK_liquid_pint",
        None,
        &["UK_pint", "UK_pints", "imperial_pint", "imperial_pints"],
        &[],
    ),
    amend(
        "UK_fluid_ounce",
        None,
        &["imperial_fluid_ounce", "imperial_fluid_ounces"],
        &[],
    ),
    // NIST (2023): these are now based on the international foot.
    amend("fathom", Some("6 foot"), &[], &[]),
    amend("chain", Some("66 foot"), &[], &[]),
    amend("rod", Some("16.5 foot"), &[], &[]),
    amend("furlong", Some("660 foot"), &[], &[]),
    amend("horsepower", Some("550 foot force_pound/s"), &[], &[]),
    amend("footcandle", Some("lm/foot^2"), &[], &[]),
    // ----- physical constants and related units -----
    amend("electronvolt", Some("1.602176634e-19 J"), &[], &[]),
    amend("e", Some("1.602176634e-19 C"), &[], &[]),
    // CODATA 2022 (not exact).
    amend(
        "atomic_mass_unit",
        Some("1.66053906892e-27 kg"),
        &["dalton", "daltons"],
        &["Da"],
    ),
    amend("light_year", Some("9460730472580800 m"), &[], &["ly"]),
    amend("parsec", Some("648000/pi astronomical_unit"), &[], &["pc"]),
    amend("watthour", None, &[], &["Wh"]),
    // ----- astronomy and optics symbols -----
    amend("arc_degree", None, &[], &["deg"]),
    amend("arc_minute", None, &[], &["arcmin"]),
    amend("arc_second", None, &[], &["arcsec"]),
    amend("angstrom", None, &[], &["AA"]),
];

/// The units that UDUNITS does not have.
pub(crate) static EXTRA_UNITS: &[UnitEntry] = &[
    // The total electron content unit.
    UnitEntry {
        def: Def::Expr("1e16 m-2"),
        names: &[],
        symbols: &["TECU"],
    },
    // A count, as UDUNITS' `count` is. Not the symbol `ph`, which is the phot (10⁴ lx).
    UnitEntry {
        def: Def::Expr("1"),
        names: &["photon", "photons"],
        symbols: &[],
    },
    UnitEntry {
        def: Def::Expr("10 C"),
        names: &["abcoulomb", "abcoulombs"],
        symbols: &["abC"],
    },
    UnitEntry {
        def: Def::Expr("1e-26 W m-2 Hz-1"),
        names: &["jansky", "janskys"],
        symbols: &["Jy"],
    },
    UnitEntry {
        def: Def::Expr("14 avoirdupois_pound"),
        names: &["stone", "stones"],
        symbols: &[],
    },
    // Exactly 1/760 atmosphere; UDUNITS makes it a name of the (conventional) mmHg, which is
    // 133.322387415 Pa.
    UnitEntry {
        def: Def::Expr("101325/760 Pa"),
        names: &["torr", "torrs"],
        symbols: &["Torr"],
    },
    UnitEntry {
        def: Def::Expr("mile/hour"),
        names: &["mile_per_hour", "miles_per_hour"],
        symbols: &["mph"],
    },
    UnitEntry {
        def: Def::Expr("km/hour"),
        names: &["kilometer_per_hour", "kilometers_per_hour"],
        symbols: &["kph"],
    },
    // Astronomy's milli- and micro-arcsecond (astropy, FITS): symbols of their own, since
    // `mas` would otherwise not parse and `uas` is no prefixed symbol.
    UnitEntry {
        def: Def::Expr("1e-3 arc_second"),
        names: &["milliarcsecond", "milliarcseconds"],
        symbols: &["mas"],
    },
    UnitEntry {
        def: Def::Expr("1e-6 arc_second"),
        names: &["microarcsecond", "microarcseconds"],
        symbols: &["uas", "µas", "μas"],
    },
];
