from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tfs

from optics_functions.constants import BETA, IMAG, NAME, PHASE_ADV, REAL, TUNE, S, X, Y
from optics_functions.rdt import calculate_rdts, generator, get_all_to_order, jklm2str, str2jklm
from optics_functions.utils import prepare_twiss_dataframe

INPUT = Path(__file__).parent.parent / "inputs"


@pytest.mark.basic
def test_jklm_str():
    n = 5
    rdt_list = get_all_to_order(n)
    rdt_list2 = [str2jklm(jklm2str(*r)) for r in rdt_list]
    assert rdt_list == rdt_list2
    assert (sum(str2jklm(r)) == 3 for r in ["F1002", "F1101", "F1020"])
    assert (sum(str2jklm(r)) == 4 for r in ["F2002", "F2011", "F1201"])


@pytest.mark.basic
def test_get_all_to_order():
    n = 5
    rdt_list = get_all_to_order(n)
    assert all(sum(jklm) <= n for jklm in rdt_list)
    assert len(set(rdt_list)) == len(rdt_list)


@pytest.mark.basic
def test_generator():
    n = 5
    rdt_all = generator(list(range(2, n + 1)))
    rdt_skew = generator(list(range(2, n + 1)), normal=False)
    rdt_normal = generator(list(range(2, n + 1)), skew=False)
    rdt_cc = generator(list(range(2, n + 1)), complex_conj=False)

    for o in rdt_all:
        assert len(rdt_all[o]) == 2 * len(rdt_skew[o])
        assert len(rdt_all[o]) == 2 * len(rdt_normal[o])
        assert len(rdt_all[o]) == 2 * len(rdt_cc[o])
        assert set(rdt_all[o]) == set(rdt_skew[o] + rdt_normal[o])
        assert all(is_odd(sum(rdt[2:4])) for rdt in rdt_skew[o])
        assert all(is_even(sum(rdt[2:4])) for rdt in rdt_normal[o])
        rdt_cc2 = set(rdt_all[o]) - set(rdt_cc[o])
        assert all((r[1], r[0], r[3], r[2]) in rdt_cc[o] for r in rdt_cc2)


@pytest.mark.basic
def test_generator_vs_all_to_order():
    n = 5
    rdt_dict = generator(list(range(2, n + 1)))
    rdt_list = get_all_to_order(n)
    rdt_list2 = []
    for o, v in rdt_dict.items():
        rdt_list2 += v

    set_rdts = set(rdt_list)
    set_rdts2 = set(rdt_list2)
    assert not len(set_rdts2 - set_rdts)
    assert not len(set_rdts - set_rdts2)


@pytest.mark.basic
def test_rdts_normal_sextupole_bump():
    df = get_df(n=7)
    df = prepare_twiss_dataframe(df_twiss=df)
    df.loc["3", "K2L"] = 1
    df.loc["5", "K2L"] = -1

    df_rdts = calculate_rdts(df, rdts=["F1002", "F2001"])
    df_diff, df_jump = get_absdiff_and_jumps(df_rdts)
    assert not df_rdts.isna().any().any()
    assert not df_jump["F2001"].any()
    assert df_jump.loc[["3", "5"], "F1002"].all()
    assert not df_jump.loc[df_jump.index.difference(["3", "5"]), "F1002"].any()


@pytest.mark.basic
def test_wrong_rdt_names():
    df = get_df(n=8)
    df = prepare_twiss_dataframe(df_twiss=df)
    with pytest.raises(ValueError):
        calculate_rdts(df, rdts=["F10003", "F1002"])

    with pytest.raises(ValueError):
        calculate_rdts(df, rdts=["F102", "F1002"])

    with pytest.raises(ValueError):
        calculate_rdts(df, rdts=["M1003"])

    with pytest.raises(ValueError):
        calculate_rdts(df, rdts=["F1000"])


@pytest.mark.basic
def test_missing_columns():
    df = get_df(n=8)
    with pytest.raises(KeyError) as e:
        calculate_rdts(df, rdts=["F1002"])
    assert "K2L" in str(e.value)

    df["K2L"] = 1
    with pytest.raises(KeyError) as e:
        calculate_rdts(df, rdts=["F1002", "F2001"])
    assert "K2SL" in str(e.value)

    df["K2SL"] = 1
    with pytest.raises(KeyError) as e:
        calculate_rdts(df, rdts=["F2001", "F1002"], feeddown=1)
    assert "K3L" in str(e.value)

    df = df.drop(columns=[f"{PHASE_ADV}{X}"])
    with pytest.raises(KeyError) as e:
        calculate_rdts(df, rdts=["F2001", "F1002"])
    assert f"{PHASE_ADV}{X}" in str(e.value)


@pytest.mark.basic
def test_real_terms_and_hamiltonians():
    rng = np.random.default_rng(2047294792)
    n = 12
    df = get_df(n=n)
    df = prepare_twiss_dataframe(df_twiss=df)
    df.loc[:, "K2L"] = rng.random(n)
    df.loc[:, "K2SL"] = rng.random(n)
    rdts = ["F1002", "F2001"]
    df_rdts = calculate_rdts(df, rdts=rdts, complex_columns=False, hamiltionian_terms=True)

    n_rdts = len(rdts)
    assert all(np.real(df_rdts) == df_rdts)
    assert len(df_rdts.columns) == 4 * n_rdts
    assert df_rdts.columns.str.match(f".+{REAL}$").sum() == 2 * n_rdts
    assert df_rdts.columns.str.match(f".+{IMAG}$").sum() == 2 * n_rdts
    assert df_rdts.columns.str.match("F").sum() == 2 * n_rdts
    assert df_rdts.columns.str.match("H").sum() == 2 * n_rdts


@pytest.mark.basic
def test_rdts_save_memory():
    rng = np.random.default_rng(2047294792)
    n = 10
    df = get_df(n=n)
    df = prepare_twiss_dataframe(df_twiss=df)
    df.loc[:, "K2L"] = rng.random(n)
    df.loc[:, "K2SL"] = rng.random(n)

    df_save = calculate_rdts(df, rdts=["F1002", "F2001"], loop_phases=True)
    df_notsave = calculate_rdts(df, rdts=["F1002", "F2001"], loop_phases=False)
    assert not df_save.isna().any().any()
    assert ((df_save - df_notsave).abs() < 1e-14).all().all()


@pytest.mark.basic
def test_rdts_skew_octupole_bump():
    df = get_df(n=8)
    df = prepare_twiss_dataframe(df_twiss=df)
    df.loc["3", "K3SL"] = 1
    df.loc["5", "K3SL"] = -1

    df_rdts = calculate_rdts(df, rdts=["F4000", "F3001"])
    df_diff, df_jump = get_absdiff_and_jumps(df_rdts)
    assert not df_rdts.isna().any().any()
    assert not df_jump["F4000"].any()
    assert df_jump.loc[["3", "5"], "F3001"].all()
    assert not df_jump.loc[df_jump.index.difference(["3", "5"]), "F3001"].any()


@pytest.mark.basic
def test_rdts_normal_octupole_to_sextupole_feeddown():
    df = get_df(n=15)
    df = prepare_twiss_dataframe(df_twiss=df)
    df_comp = df.copy()

    df.loc["3", "K3L"] = 1
    df.loc["5", "K3L"] = -1

    df_comp.loc["3", ["K2L", "K2SL"]] = 1
    df_comp.loc["5", ["K2L", "K2SL"]] = -1

    df_rdts = calculate_rdts(df, rdts=["F1002", "F2001"], feeddown=1)
    df_rdts_comp = calculate_rdts(df_comp, rdts=["F1002", "F2001"])

    assert not df_rdts["F2001"].any()
    assert not df_rdts["F1002"].any()

    # Feed-down K3L -> K2L
    df["X"] = 1
    df["Y"] = 0
    df_rdts = calculate_rdts(df, rdts=["F1002", "F2001"], feeddown=1)
    assert not df_rdts["F2001"].any()
    assert df_rdts["F1002"].all()
    assert all(df_rdts["F1002"] == df_rdts_comp["F1002"])

    # Feed-down K3L -> K2SL
    df["X"] = 0
    df["Y"] = 1
    df_rdts = calculate_rdts(df, rdts=["F1002", "F2001"], feeddown=1)
    assert not df_rdts["F1002"].any()
    assert df_rdts["F2001"].all()
    assert all(df_rdts["F2001"] == df_rdts_comp["F2001"])

    # Feed-down K3L -> K2L, K2SL
    df["X"] = 1
    df["Y"] = 1
    df_rdts = calculate_rdts(df, rdts=["F1002", "F2001"], feeddown=1)
    assert all(df_rdts["F1002"] == df_rdts_comp["F1002"])
    assert all(df_rdts["F2001"] == df_rdts_comp["F2001"])


@pytest.mark.basic
@pytest.mark.parametrize("orbit, displacement", ((3e-4, 0.0), (0.0, 1e-3), (3e-4, 1e-3)))
def test_rdts_feeddown_from_displaced_sextupole(orbit, displacement):
    """A sextupole displaced by dy, with the orbit at y, acts as skew quadrupole K2L * (y - dy)."""
    k2l = 2.0
    index = ["A", "B", "C"]
    df_twiss = tfs.TfsDataFrame(
        {
            S: [0.0, 1.0, 2.0],
            "BETX": [10.0, 20.0, 15.0],
            "BETY": [12.0, 8.0, 30.0],
            "MUX": [0.0, 0.1, 0.2],
            "MUY": [0.0, 0.07, 0.25],
            "X": 0.0,
            "Y": orbit,
            "K2L": [0.0, k2l, 0.0],
        },
        index=index,
        headers={"Q1": 0.31, "Q2": 0.32},
    )
    df_errors = tfs.TfsDataFrame({S: [0.0, 1.0, 2.0], "DY": [0.0, displacement, 0.0]}, index=index)
    df_misaligned = prepare_twiss_dataframe(df_twiss, df_errors)
    res = calculate_rdts(df_misaligned, rdts=["F1001", "F1010"], feeddown=1)

    # K2L * (x + iy) = K1L + i * K1SL
    df_skew = df_twiss.assign(X=0.0, Y=0.0, K2L=0.0, K1SL=[0.0, k2l * (orbit - displacement), 0.0])
    ref = calculate_rdts(prepare_twiss_dataframe(df_skew), rdts=["F1001", "F1010"])
    assert (ref.abs() > 0).all().all()
    np.testing.assert_allclose(res.to_numpy(), ref.to_numpy(), rtol=1e-12)


@pytest.mark.basic
def test_rdts_normal_dodecapole_to_octupole_feeddown():
    df = get_df(n=7)
    df = prepare_twiss_dataframe(df_twiss=df)
    df_comp = df.copy()

    df.loc["3", "K5L"] = 1
    df.loc["5", "K5L"] = -1

    df_comp.loc["3", ["K3L", "K3SL"]] = 1
    df_comp.loc["5", ["K3L", "K3SL"]] = -1

    df_rdts = calculate_rdts(df, rdts=["F1003", "F0004"], feeddown=2)
    df_rdts_comp = calculate_rdts(df_comp, rdts=["F1003", "F0004"])

    assert not df_rdts["F1003"].any()
    assert not df_rdts["F0004"].any()

    # Feed-down K5L -> (x**2-y**2)/2 K3L , xy K3SL
    # Feed-down K5L -> K3L
    df["X"] = 1
    df["Y"] = 0
    df_rdts = calculate_rdts(df, rdts=["F1003", "F0004"], feeddown=2)
    assert not df_rdts["F1003"].any()
    assert df_rdts["F0004"].all()
    assert all(df_rdts["F0004"] == 0.5 * df_rdts_comp["F0004"])

    # Feed-down K5L -> K3L
    df["X"] = 0
    df["Y"] = 1
    df_rdts = calculate_rdts(df, rdts=["F1003", "F0004"], feeddown=2)
    assert not df_rdts["F1003"].any()
    assert df_rdts["F0004"].all()
    assert all(df_rdts["F0004"] == -0.5 * df_rdts_comp["F0004"])

    # Feed-down K5L -> K3SL
    df["X"] = 1
    df["Y"] = 1
    df_rdts = calculate_rdts(df, rdts=["F1003", "F0004"], feeddown=2)
    assert not df_rdts["F0004"].any()
    assert df_rdts["F1003"].all()
    assert all(df_rdts["F1003"] == df_rdts_comp["F1003"])

    # Feed-down K5L -> (x**2-y**2)/2 K3L , xy K3SL
    df["X"] = 1
    df["Y"] = 0.5
    df_rdts = calculate_rdts(df, rdts=["F1003", "F0004"], feeddown=2)
    assert all((df_rdts["F0004"] - 0.375 * df_rdts_comp["F0004"]).abs() <= 1e-15)
    assert all(df_rdts["F1003"] == 0.5 * df_rdts_comp["F1003"])


@pytest.mark.extended
def test_coupling_bump_sextupole_rdts():
    input_dir = INPUT / "coupling_bump"
    df_twiss = tfs.read(input_dir / "twiss.lhc.b1.coupling_bump.tfs", index=NAME)
    df_ptc_rdt = tfs.read(input_dir / "ptc_rdt.lhc.b1.coupling_bump.tfs", index=NAME)
    df_twiss = prepare_twiss_dataframe(df_twiss=df_twiss)
    rdt_names = ["F1002", "F3000"]
    df_rdt = calculate_rdts(df_twiss, rdt_names)

    for rdt in rdt_names:
        rdt_ptc = df_ptc_rdt[f"{rdt}{REAL}"] + 1j * df_ptc_rdt[f"{rdt}{IMAG}"]
        assert arrays_are_close_almost_everywhere(df_rdt[rdt], rdt_ptc, rtol=1e-2, percentile=0.9)


# Helper -----------------------------------------------------------------------


def get_df(n):
    """Fake DF with nonsense values."""
    qx, qy = 1.31, 1.32
    phx, phy = f"{PHASE_ADV}{X}", f"{PHASE_ADV}{Y}"
    betax, betay = f"{BETA}{X}", f"{BETA}{Y}"
    df = tfs.TfsDataFrame(
        index=[str(i) for i in range(n)],
        columns=[S, X, Y, betax, betay, phx, phy],
        headers={f"{TUNE}1": qx, f"{TUNE}2": qy},
    )
    df[S] = np.linspace(0, n, n)
    df[phx] = np.linspace(0, qx, n + 1)[:n]
    df[phy] = np.linspace(0, qy, n + 1)[:n]
    df[betax] = 1
    df[betay] = 1
    df[[X, Y]] = 0
    return df


def get_absdiff_and_jumps(df_rdts):
    df_temp = pd.concat(
        [pd.DataFrame(df_rdts), pd.DataFrame(df_rdts.iloc[[0], :].to_numpy(), index=["temp"])],
        axis="index",
    )
    df_diff = df_temp.abs().diff().shift(-1).iloc[:-1, :]
    df_jump = df_diff.abs() > 1e-15
    return df_diff, df_jump


def is_odd(n: int):
    return bool(n % 2)


def is_even(n: int):
    return not bool(n % 2)


def arrays_are_close_almost_everywhere(array1, array2, rtol=1e-2, atol=None, percentile=0.9):
    if atol is None:
        atol = rtol * np.mean(np.abs(array2))
    return sum(
        np.isclose(np.abs(array1), np.abs(array2), rtol=rtol, atol=0)
        | np.isclose(np.abs(array1), np.abs(array2), rtol=0, atol=atol)
    ) > percentile * len(array1)
