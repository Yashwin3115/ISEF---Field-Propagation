# Whiteboard derivations (practice sheet)

Seven derivations a judge is likely to ask about. Each has:
- the setup (what to draw);
- the steps;
- the one-line answer;
- how it connects to our results.

Practise each one until you can do it in under 2 minutes without notes.

Symbols:

| Symbol | Meaning |
|---|---|
| I | Current (A) |
| σ | Conductivity (S/m); saline ≈ 1.5 |
| φ | Voltage in the fluid |
| r | Distance |
| J | Current density (A/m²) |
| E | Electric field |
| μ0 | 4π×10⁻⁷ |

---

## 1. Point source on an insulating chip: φ = I/(2πσr)

**Draw:** a flat line (the chip) with a dot on it (the electrode) and a
half-circle of radius r above it.

**Steps:**
1. The current I leaves the dot and spreads evenly into the fluid. It cannot
   go into the chip, which is an insulator, so it fills a **half**-sphere of
   area 2πr².
2. Current density: J = I / (2πr²).
3. Ohm's law in a fluid: J = σE, so E = I / (2πσr²).
4. Voltage is the integral of the field from r out to infinity, where φ = 0:
   φ(r) = ∫ᵣ^∞ I/(2πσr'²) dr' = **I/(2πσr)**.

**Notes:**
- In open fluid (a full sphere, 4πr²) you get I/(4πσr). The chip doubles
  the voltage.
- **Where it breaks:**
  - At r → 0 it goes to infinity. A real pad has a size, so the voltage
    over it is finite (derivation 2).
  - Far away, the current has to come back to the return electrode. The
    formula assumes it comes back from infinity (derivation 4).

**Our result:** the formula is within ~1% from about 1 to 5 pitches
(17.5–90 µm). Beyond ~10 pitches it is off by tens of percent, depending on
the return path.

---

## 2. The real pad: a disk instead of a point

**Draw:** a disk of radius a on the chip, and a point at height z on its axis.

**Steps (uniform current over the disk):**
1. Split the disk into rings of radius s and width ds. Each ring carries
   current dI = (I/πa²) · 2πs ds.
2. Each ring is at distance √(s² + z²) from the point. Use derivation 1 for
   each piece and add them up:

       φ(z) = ∫₀ᵃ (I/πa²)·2πs ds / (2πσ√(s²+z²))
            = (I/(πσa²)) · (√(a²+z²) − z)

**Checks you can show:**
- **Far away (z ≫ a):** √(a²+z²) ≈ z + a²/(2z), so φ ≈ I/(2πσz). This is
  the point source again.
- **On the pad (z = 0):** φ = I/(πσa), which is **finite**. The point source
  says infinity.

**Number:**
- Our pad has an equivalent radius a ≈ 5.8 µm. At z = 1 µm the point source
  gives a voltage about 3.4× too big.
- That is why the point source "fires" an axon over the pad far too easily.
  The full model needs about **4.1×** the dose.

**Bonus:** for a metal (equipotential) disk the spreading resistance is
R = 1/(4σa). The solver matched this to 0.17%.

---

## 3. Activating function: why the dose error matters for neurons

**Draw:** a horizontal axon at height h above the chip, with the electrode
directly below x = 0.

**Idea:** an axon is a cable. Current enters the membrane wherever the
outside voltage **curves**. The drive is the activating function

    f(x) ∝ ∂²φ/∂x²

where f > 0 depolarizes (pushes toward firing).

**Steps (point source):**
1. Along the axon, φ(x) = I / (2πσ√(x²+h²)).
2. Take the derivative twice:

       ∂²φ/∂x² = (I/(2πσ)) · (2x² − h²)/(x²+h²)^(5/2)

3. Right over the electrode (x = 0): **∂²φ/∂x² = −I/(2πσh³)**.
   - For a cathodic (negative) pulse this is positive, so the axon
     depolarizes under the electrode.
   - On the sides (|x| > h/√2) the sign flips and the axon hyperpolarizes.

**Key point:** the drive grows as **1/h³**. When the axon is only 1 µm above
the chip, the point source's spike is huge and only ~1 µm wide. The real pad
smooths it out.

**Our result:**
- The peak activating-function ratio (point / real) is about 40×, but the
  threshold ratio is only about 4.1×.
- The membrane takes time to charge, and the axon averages the drive over
  its length.
- So the activating-function shortcut fails: only 8 of 79 points were within
  ±20%.
- This is H3's "map where it fails".

---

## 4. The 2h/π decay length (top-plate return)

**Draw:** a fluid layer of height h. The floor is the insulating chip and the
top is a grounded metal plate (the return). The electrode is on the floor.

**Steps:**
1. Far from the electrode, φ satisfies Laplace's equation, ∇²φ = 0.
2. Boundary conditions:
   - Floor: no current flows into the insulating chip, so ∂φ/∂z = 0 at
     z = 0.
   - Top: the plate is grounded, so φ = 0 at z = h.
3. Separate variables: φ = R(r) · Z(z).
   - Z must satisfy both conditions, so Z = cos(kz) with cos(kh) = 0.
   - That gives **k = π/(2h), 3π/(2h), 5π/(2h), …**
4. The radial part then decays like K₀(kr) ~ e^(−kr)/√r. The slowest mode
   (the first k) wins far away:

       φ ~ e^(−r/λ) with **λ = 1/k = 2h/π**

**Picture:** the top plate "catches" the current, so far away it dies off
exponentially instead of as 1/r. Every height gives the same curve when you
plot against r/h.

**Our result:**
- The fitted decay was about 0.88 × 2h/π. That is expected, not an error:
  the extra 1/√r factor in K₀ makes a plain exponential fit look shorter.
  The exact series gives the same 0.88 in the same window (ratio 1.0008).
- The collapse across 4 heights had a median spread of 0.28%.

---

## 5. Magnetic field below the chip: B = μ0I/(2πρ), and why H4 failed

**Draw:**
- the chip as a horizontal line, with the fluid above it;
- a vertical wire bringing current I up through the chip to the pad;
- a dashed circle of radius ρ around the wire, **below** the chip, where an
  NV sensor would sit.

**Steps:**
1. Ampère's law: ∮ B·dl = μ0 × (current through the loop).
2. The only current crossing a horizontal loop below the chip is the wire's
   I. The fluid currents stay above the chip, because it is an insulator.
3. With one pad, everything is symmetric around the wire, so B is the same
   all the way round the circle:

       B · 2πρ = μ0 I  →  **B = μ0 I/(2πρ)**

4. This is exactly the field of an infinitely long straight wire. The
   current spreading in the fluid and the return position do not change it.
   We checked numerically: the return-dependent part is < 0.5%.

**Why H4 failed:**
- H4 hoped that the fluid, wire and return fields would cancel. They don't:
  below the chip you see the full wire field.
- At 9.33 µA and 20 µm: B = (4π×10⁻⁷ × 9.33×10⁻⁶) / (2π × 20×10⁻⁶)
  ≈ **93 nT**. The solver gave 93.5 nT.
- The axon's own field is only ~20 pT. So the magnetic stimulus/axon ratio
  is about 4500, versus about 1100 for the electric one.

**Be honest about the symmetry:** step 3 uses symmetry. Our claim that the
return position doesn't matter even without symmetry is shown numerically
(< 0.5%), not proved on the board.

---

## 6. The NV direction null (Aim 4 idea)

**Draw:** an arrow B_s (stimulus field), a second arrow B_a (axon field) at
an angle to it, and the NV sensor axis n̂.

**Steps:**
1. An NV sensor measures only the component of B along its axis: S = B·n̂.
2. The stimulus field points (almost) one way. Put n̂ perpendicular to it.
   The stimulus then reads 0 and the axon still reads its perpendicular part
   B_a⊥.
3. If the alignment is off by an angle δ, the stimulus leaks in as
   |B_s| sin δ:

       ratio = |B_s| sin δ / B_a⊥

4. Compared with recording the voltage, our model says
   (electric ratio)/(magnetic ratio) = 0.256 at every distance. So:

       gain over the electrode ≈ 0.256 / sin δ   (≈ 14.7× at δ = 1°)

5. **Calibration limit:** you can only find the null to within the sensor
   noise, δ_cal ≈ η / (|B_s| √(T·N)). Put that into step 3:

       ratio ≈ η / (B_a⊥ √(T·N))

   The stimulus size cancels out. Our numbers give ≈ **3.4** at every
   distance (vs ~1100 electric).

**The catch:** see derivation 7.

> **Dec 26, 2026 correction:** 3.4 is after calibration and ~1100 is raw, so they are not like for like; 3.4 becomes about 5 with the corrected axon field. The original numbers are kept here as a record. Corrected numbers: `notes/QUANTUM_RECHECK.md`.

---

## 7. Averaging: how many trials do you need?

> **Dec 26, 2026 correction:** the 2x10^5 trials assumed a sensor nobody can build. The method below is still right. The original numbers are kept here as a record. Corrected numbers: `notes/QUANTUM_RECHECK.md`.

**Steps:**
1. Repeat a trial N times and average. The signal stays the same and the
   random noise shrinks as 1/√N, so SNR_N = SNR₁ · √N.
2. To reach SNR = 5: N = (5 / SNR₁)².
3. Example:
   - The NV single-shot SNR is 0.011, so N = (5/0.011)² ≈ **2×10⁵** trials,
     about 6 hours at 10 Hz.
   - The electrode has SNR₁ ≈ 4.85, so N ≈ 1.

**Conclusion:** the NV idea is a design prediction, not something you could
record with today's sensors.

---

## How to present at a whiteboard

- **Start with the picture,** then the physics law (Ohm, Ampère, Laplace),
  then the result in a box. Finish with one sentence on what our model
  showed beyond the formula.
- **Always say where the formula breaks:** near the pad (size), far away
  (return), and for the magnetic case (symmetry).
- **If you forget a step,** say the idea in words. "The current spreads over
  a half-sphere, so the density falls as 1/r²" earns credit by itself.
- **Practise the 30-second versions:**
  - (1) half-sphere → I/(2πσr);
  - (3) curvature → 1/h³;
  - (4) insulating floor and grounded top → cos(kz) → 2h/π;
  - (5) Ampère loop below the chip → μ0I/(2πρ).
