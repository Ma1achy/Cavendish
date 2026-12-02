# S12 brief: report of the planning session (2 Dec 2026)

**Written:** `docs/slices/S12.md` (shape of S6.md: what the owner can do, design on a page, 35
requirements each with test, tier, criterion and control arm, bounds, demo, budget, what moves out,
task order, calls worth a second look). `plan/tasks.yaml`: TASK-S12-01 to -03 sharpened, -04 to -12
added (valid YAML; ids not reused). `plan/PROGRESS.md`: a section for the brief and a "For George"
block with each stand-in and its default.

**Not done, and why**
- The Carlton & McCabe paper (arXiv:2308.10731) could not be read: arXiv was unreachable from the
  cloud session (DNS refusal). Its numbers in the brief are second-hand from M17 and the
  environment note, and say so; TASK-S12-05 reads the paper before anything is measured. O3's
  ranges and O5's "~16 %" depend on it.
- No code, no cargo run (documents only; no GPU tier touched).
- `plan/tasks.yaml` already had a duplicate id, `TASK-S3-20`, from before this change; left alone.

**Calls worth a second look:** brief §9. Chiefly: the mask's centred 101-shot window (the alternative
roughly doubles the fraction), the masked fraction as the exit instead of the paper's sensitivity
(no dark-matter channel until S16), `by_weekday` added to S6's population, the counterweight default,
seismic as a closed-form `Source` on a new ambient channel with a labelled placeholder spectrum.
