"""Final-answer extraction and answer equivalence (majority-vote clustering in the style of R-Zero).

Used by the generator reward (opse.generator.reward_worker: student / teacher majority answers of the consistency
gate).

  extract(text)          content of the last brace-matched \\boxed{...}
  Grader().equiv(a, b)   answer equivalence: exact match, a "no " rule, else mathruler.grader.grade_answer in either
                         direction, each call under a hard timeout
  clusters(answers, eq)  greedy clustering: each answer joins the first cluster whose representative is equivalent
  vote(answers, m, g)    majority of clusters(): (share of m, representative, count)

An answer that could not be extracted (truncated rollout, no \\boxed) is never clustered. In R-Zero's released code it
becomes the string "None" and all such answers merge into one cluster that can win the majority; here they are left
out of every cluster (they still count in vote()'s denominator m).

Equivalence quirk (kept on purpose, it is part of the reward): any two answers that both contain the substring "no "
(case-insensitive) are equivalent, whatever else they say.
"""
import concurrent.futures as cf
import multiprocessing as mp


def extract(text):
    """Content of the LAST \\boxed{...}, brace-depth matched; None if absent."""
    if not text:
        return None
    tag = "\\boxed{"
    start = text.rfind(tag)
    # rfind on the opening tag gives the last box directly; walking forward from it only has to balance braces,
    # which handles \frac{a}{b} inside.
    while start != -1:
        i = start + len(tag)
        depth = 1
        j = i
        while j < len(text):
            c = text[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[i:j]
            j += 1
        # Unclosed last box (cut mid-answer): fall back to the previous one.
        start = text.rfind(tag, 0, start)
    return None


def _grade(a, b):
    from mathruler.grader import grade_answer
    return bool(grade_answer(a, b))


def _warm():
    import mathruler.grader  # noqa: F401
    return True


class Grader:
    """Answer equivalence with a hard per-call timeout.

    grade_answer goes through sympy and can hang on adversarial strings. signal.alarm is not an option (the caller is
    a Ray actor method that need not run on the main thread), so each call runs in a persistent single-process spawn
    pool, and a timeout kills and rebuilds that pool (the call then counts as "not equivalent"). spawn, not fork: the
    reward worker's parent process holds a CUDA context.
    """

    # Consecutive broken-pool recycles tolerated before giving up. A worker that cannot start (bad __main__ path or
    # sys.path inside the Ray actor) makes every call fail instantly; returning False there would quietly reduce
    # equivalence to string equality for the whole run.
    MAX_BROKEN = 3

    def __init__(self, timeout=10.0, grade_fn=None):
        self.timeout = float(timeout)
        self.grade_fn = grade_fn or _grade
        self._ex = None
        self.n_timeouts = 0
        self.n_broken = 0           # pool deaths other than timeouts (metric)
        self.n_errors = 0           # grade_fn raised inside a healthy worker
        self._broken_run = 0

    def _pool(self):
        if self._ex is None:
            self._ex = cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            # Pay spawn + sympy import here, outside the per-call budget: otherwise the first call after every recycle
            # would time out too. A failure here is an environment problem, not a hard answer, so it raises instead of
            # degrading every grade to False.
            try:
                self._ex.submit(_warm).result(timeout=300)
                ok = self._ex.submit(_grade, "1/2", "0.5").result(timeout=60)
            except Exception as e:
                self._recycle()
                raise RuntimeError(f"answer grader pool failed to start: {e!r}") from e
            if ok is not True:
                self._recycle()
                raise RuntimeError(f"answer grader self-test failed: grade_answer('1/2','0.5') returned {ok!r}")
        return self._ex

    def _recycle(self):
        ex, self._ex = self._ex, None
        if ex is None:
            return
        # shutdown() alone would wait for the hung call; kill the worker first.
        for p in list(getattr(ex, "_processes", {}).values()):
            try:
                p.kill()
            except Exception:
                pass
        try:
            ex.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    def _call(self, a, b):
        ex = self._pool()           # raises if the pool cannot be (re)built
        try:
            res = bool(ex.submit(self.grade_fn, a, b).result(timeout=self.timeout))
        except cf.TimeoutError:
            self.n_timeouts += 1
            self._recycle()
            return False
        except cf.process.BrokenProcessPool as e:
            self.n_broken += 1
            self._broken_run += 1
            self._recycle()
            if self._broken_run > self.MAX_BROKEN:
                raise RuntimeError(f"answer grader pool broke {self._broken_run} times in a row") from e
            return False
        except Exception:
            # grade_fn raised on this input: not equivalent; the worker is fine.
            self.n_errors += 1
            self._broken_run = 0
            return False
        self._broken_run = 0
        return res

    def equiv(self, a, b):
        """Are answers a and b equivalent? (exact match, the "no " rule, else grade_answer in either direction)"""
        if a == b:
            return True
        if "no " in a.lower() and "no " in b.lower():
            return True
        return self._call(a, b) or self._call(b, a)

    def close(self):
        self._recycle()


def _invalid(a):
    """Answers that never join a cluster: None (not extracted), "" and the literal "None"."""
    return a is None or a == "" or a == "None"


def clusters(answers, equiv):
    """[(representative, count)] by greedy equivalence: each valid answer joins the first cluster whose representative
    is equivalent (equiv(answer, representative)), else opens a new one. Invalid answers (see _invalid) are skipped."""
    reps, counts = [], []
    for a in answers:
        if _invalid(a):
            continue
        for k, r in enumerate(reps):
            if equiv(a, r):
                counts[k] += 1
                break
        else:
            reps.append(a)
            counts.append(1)
    return list(zip(reps, counts))


def vote(answers, m, grader):
    """Majority vote over `answers` (clusters() with grader.equiv).

    Returns (p, majority, count) with p = count / m; unextractable answers are excluded from clustering but stay in
    the denominator m. Ties go to the first cluster formed."""
    cl = clusters(answers, grader.equiv)
    if not cl:
        return 0.0, None, 0
    counts = [c for _, c in cl]
    k = max(range(len(counts)), key=lambda j: counts[j])   # first max on ties
    return counts[k] / max(m, 1), cl[k][0], counts[k]
