"""원본 형식의 작은 밤을 만들어 build_night 를 검사한다."""
import numpy as np
import pandas as pd
import scipy.io as sio

from src.common.build_cache import build_night, is_dst_day, parse_rec_start


def test_parse_rec_start_est_edt():
    # 실제 Bidslab00/1: 2021-12-02 23:11:25 EST = 04:11:25 UTC 다음날
    assert parse_rec_start("2021-12-02 23:11:25") == 1638504685.0
    # 여름(EDT, UTC-4)
    assert parse_rec_start("2021-08-08 01:22:08") == 1628400128.0
    # 2022-03-13 서머타임 시작일 당일 밤: 23시는 이미 EDT
    assert parse_rec_start("2022-03-13 23:00:00") == 1647226800.0


def test_dst_day_flag():
    assert is_dst_day(parse_rec_start("2022-03-12 23:00:00"), 900)  # 전환 전날 밤
    assert is_dst_day(parse_rec_start("2021-11-06 23:30:00"), 900)
    assert not is_dst_day(parse_rec_start("2022-01-15 23:00:00"), 900)


def _write_raw_night(d, rec_local, rec_unix, expert, auto):
    d.mkdir(parents=True)
    sio.savemat(d / "labels.mat", {
        "recStart": np.array([rec_local]),
        "expert_label": np.array(expert, dtype=np.uint8)[None, :],
        "dreem_label": np.array(auto, dtype=np.uint8)[None, :],
    })
    # 심박: rec_start 기준 -10, 0, 29.9, 30, 89.9, 90(구간 밖) 초
    hr_rel = np.array([-10, 0, 29.9, 30, 89.9, 90.0])
    pd.DataFrame({"t": rec_unix + hr_rel, "bpm": [60, 61, 62, 63, 64, 65]}).to_csv(d / "hr.csv", header=False, index=False)
    acc_rel = np.arange(-5, 95, 0.5)
    pd.DataFrame({"Timestamp": rec_unix + acc_rel, "x": 0.0, "y": 0.0, "z": -1.0}).to_csv(d / "motion.csv", index=False)


def test_build_night(tmp_path):
    rec_local = "2021-12-02 23:11:25"
    rec_unix = 1638504685.0
    raw = tmp_path / "raw" / "Bidslab99" / "2"
    _write_raw_night(raw, rec_local, rec_unix, expert=[0, 2, 5], auto=[0, 2, 3, 3])
    row = build_night(raw, tmp_path / "cache")
    z = np.load(tmp_path / "cache" / "Bidslab99" / "2.npz")

    assert row["n_epoch"] == 3 and row["n_auto"] == 4
    assert row["auto_ok"] == 0  # 길이가 다르면 자동으로 0
    assert list(z["label_expert"]) == [0, 2, -1]
    assert list(z["label_auto"]) == [0, 2, 3, 3]  # 자동 라벨은 원래 길이 보존
    assert float(z["rec_start"]) == rec_unix
    # -10초와 90초(=30·n_epoch)는 빠지고 0, 29.9, 30, 89.9 만 남는다
    np.testing.assert_allclose(z["hr_t"], [0, 29.9, 30, 89.9], atol=1e-4)
    assert row["n_hr_dropped"] == 2
    assert z["acc_t"].min() >= 0 and z["acc_t"].max() < 90
    assert z["acc_xyz"].shape == (len(z["acc_t"]), 3) and z["acc_xyz"].dtype == np.float32
    assert row["n_W"] == 1 and row["n_N2"] == 1 and row["n_unknown"] == 1
    assert abs(row["hr_first"] + 10) < 1e-4


def test_truncated_csv(tmp_path):
    from src.common.build_cache import read_hr, read_motion
    hr = tmp_path / "hr.csv"
    hr.write_text("100.0,60.0\n105.0,61.0\n110.0,62.0")  # 원본 hr.csv 처럼 줄바꿈 없이 끝나도 마지막 줄 유지
    t, bpm, bad = read_hr(hr)
    assert list(t) == [100.0, 105.0, 110.0] and bad == 0
    hr.write_text("100.0,60.0\n105.0,61.0\n110.0")  # Bidslab42/3 처럼 마지막 줄에 값이 없음
    t, bpm, bad = read_hr(hr)
    assert list(t) == [100.0, 105.0] and bad == 1
    hr.write_text("100.0,60.0\n105.0\n110.0,62.0\n")  # 값이 빠진 줄
    t, bpm, bad = read_hr(hr)
    assert list(t) == [100.0, 110.0] and bad == 1
    mo = tmp_path / "motion.csv"
    mo.write_text("Timestamp,x,y,z\n1.0,0,0,-1\n1.02,0,0,-1\n1")
    t, xyz, bad = read_motion(mo)
    assert len(t) == 2 and xyz.shape == (2, 3) and bad == 1
    mo.write_text("Timestamp,x,y,z\n1.0,0,0,-1\n1.02,0,0,-1\n1.04,0,0,-0.8")  # 열 4개지만 z가 잘림(Bidslab42/1)
    t, xyz, bad = read_motion(mo)
    assert len(t) == 2 and bad == 1


def test_rec_start_fix_applied_before_trim(tmp_path, monkeypatch):
    import src.common.build_cache as bc
    rec_local, rec_unix = "2021-12-02 23:11:25", 1638504685.0
    raw = tmp_path / "raw" / "Bidslab99" / "3"
    _write_raw_night(raw, rec_local, rec_unix, expert=[0, 2, 2], auto=[0, 2, 2])
    # 워치가 라벨보다 60초 늦은 상황을 흉내: rec_start 에 +60 보정
    monkeypatch.setitem(bc.REC_START_FIX_SEC, ("Bidslab99", 3), 60.0)
    row = bc.build_night(raw, tmp_path / "cache")
    z = np.load(tmp_path / "cache" / "Bidslab99" / "3.npz")
    assert float(z["rec_start"]) == rec_unix + 60
    assert row["rec_start_fix_sec"] == 60.0
    # 원본 rel 시각 [-10, 0, 29.9, 30, 89.9, 90] − 60 → [−70, −60, −30.1, −30, 29.9, 30] → 구간 안 29.9, 30
    np.testing.assert_allclose(z["hr_t"], [29.9, 30.0], atol=1e-4)
    assert abs(row["watch_start_off_raw"] - row["watch_start_off"] - 60) < 1e-6
