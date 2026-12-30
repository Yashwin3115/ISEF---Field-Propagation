import math, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import picoscope_io as P


def _write(path, text, enc="utf-8"):
    with open(path, "w", encoding=enc) as f:
        f.write(text)


def test_basic_units_and_clipping():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "a.csv")
    _write(p, "Time,Channel A,Channel B\n(ms),(mV),(V)\n\n-0.001,1.5,0.2\n0.000,∞,0.3\n0.001,-∞,0.4\n")
    tr = P.load_picoscope_csv(p)
    assert np.allclose(tr.time_s, [-1e-6, 0, 1e-6])
    a = tr.channel("A")
    assert math.isclose(a[0], 1.5e-3) and np.isnan(a[1]) and np.isnan(a[2])
    assert tr.clipped["Channel A"].tolist() == [False, True, True]
    assert np.allclose(tr.channel("B"), [0.2, 0.3, 0.4])


def test_micro_sign_latin1_and_semicolon_locale():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "b.csv")
    _write(p, "Time;Channel A\n(µs);(µV)\n0,5;12,5\n1,5;-3,0\n", enc="cp1252")
    tr = P.load_picoscope_csv(p)
    assert np.allclose(tr.time_s, [0.5e-6, 1.5e-6])
    assert np.allclose(tr.channel("A"), [12.5e-6, -3e-6])


def test_capture_set_average_drops_clipped():
    d = tempfile.mkdtemp()
    t = np.arange(-5, 20) * 1.0  # us
    for i in range(1, 12):  # natural sort must put 10, 11 after 9
        v = np.where(t >= 0, 10.0, 0.0) + (i - 6) * 0.1
        rows = "\n".join(f"{a},{b}" for a, b in zip(t, v))
        if i == 3:
            rows = rows.replace("\n0.0,", "\n0.0,∞,", 0)
            rows = rows.split("\n"); rows[7] = rows[7].split(",")[0] + ",∞"; rows = "\n".join(rows)
        _write(os.path.join(d, f"run_{i}.csv"), "Time,Channel A\n(us),(mV)\n\n" + rows + "\n")
    trs = P.load_capture_set(d)
    assert [os.path.basename(x.path) for x in trs][-2:] == ["run_10.csv", "run_11.csv"]
    mean, sem, n = P.average(trs, "A")
    assert n == 10
    assert math.isclose(mean[-1], 10e-3 + np.mean([(i - 6) * 0.1 for i in range(1, 12) if i != 3]) * 1e-3)


def test_impedance_recovers_rc():
    # electrode modelled as R1 + (R2 || C); generator 1 V sine, r_ref 1 kOhm
    R1, R2, C, rref = 50.0, 2000.0, 1e-6, 1000.0
    d = tempfile.mkdtemp()
    files = {}
    for f in [10, 100, 1000, 10000]:
        w = 2 * math.pi * f
        Zd = R1 + R2 / (1 + 1j * w * R2 * C)
        i = 1.0 / (Zd + rref)
        vmid = i * rref
        t = np.linspace(0, 5 / f, 4000, endpoint=False)
        va = np.real(1.0 * np.exp(1j * w * t))
        vb = np.real(vmid * np.exp(1j * w * t))
        p = os.path.join(d, f"z_{f}.csv")
        _write(p, "Time,Channel A,Channel B\n(s),(V),(V)\n" + "\n".join(f"{a:.9g},{b:.9g},{c:.9g}" for a, b, c in zip(t, va, vb)))
        files[f] = p
    f, mag, ph, Z = P.impedance_sweep(files, rref)
    for fi, z in zip(f, Z):
        w = 2 * math.pi * fi
        Zd = R1 + R2 / (1 + 1j * w * R2 * C)
        assert abs(z - Zd) / abs(Zd) < 1e-4


def test_current_helpers():
    vgen = P.generator_voltage_from_open_circuit(1.9091, 47e3)
    assert abs(vgen - 2.0) < 0.01
    assert abs(P.max_current(47e3) - 42.0e-6) < 0.1e-6
    assert P.max_current(18e3) > 100e-6
    assert abs(P.lsb_volts(0.05) / 101 - 3.87e-6) < 0.01e-6


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
