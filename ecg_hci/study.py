"""Counterbalanced replay-UX study recorder; no participant responses are generated."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import sqlite3
import time

import numpy as np

SEQUENCES = {1: [("A", "X"), ("B", "Y")], 2: [("B", "X"), ("A", "Y")],
             3: [("A", "Y"), ("B", "X")], 4: [("B", "Y"), ("A", "X")]}
DIMENSIONS = ("mental", "physical", "temporal", "performance_dissatisfaction", "effort", "frustration")


def tasks(task_set):
    if task_set not in {"X", "Y"}:
        raise ValueError("Unknown task set")
    rng = random.Random(510 if task_set == "X" else 511)
    return [{"id": i, "a": rng.randint(10, 40), "b": rng.randint(10, 40), "threshold": 50} for i in range(12)]


class StudyRecorder:
    def __init__(self, path, *, seed=42, clock=time.time, monotonic=time.monotonic):
        self.clock, self.monotonic = clock, monotonic
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS config(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS participants(id TEXT PRIMARY KEY, sequence INTEGER NOT NULL,
                consent_time REAL NOT NULL, test_data INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS blocks(participant TEXT, block INTEGER, condition TEXT,
                task_set TEXT, context TEXT, started REAL, questionnaire TEXT,
                PRIMARY KEY(participant,block));
            CREATE TABLE IF NOT EXISTS trials(participant TEXT, block INTEGER, task INTEGER,
                started REAL, monotonic_started REAL, ended REAL, elapsed REAL, answer INTEGER,
                correct INTEGER, skipped INTEGER, model_session TEXT, sample_offset INTEGER, applied_mode TEXT,
                PRIMARY KEY(participant,block,task));
        """)
        self.seed = seed
        row = self.db.execute("SELECT value FROM config WHERE key='seed'").fetchone()
        if row and int(row[0]) != seed:
            raise ValueError("Study allocation seed was already frozen")
        self.db.execute("INSERT OR IGNORE INTO config VALUES ('seed',?)", (str(seed),))
        self.db.commit()

    def register(self, participant, *, consent=False, test_data=False):
        if not isinstance(participant, str) or not participant.strip() or len(participant) > 64 or not consent:
            raise ValueError("A pseudonym and explicit consent are required")
        existing = self.db.execute("SELECT * FROM participants WHERE id=?", (participant,)).fetchone()
        if existing:
            if bool(existing["test_data"]) != bool(test_data):
                raise ValueError("Cannot change participant data provenance")
            return dict(existing)
        count = self.db.execute("SELECT COUNT(*) FROM participants WHERE test_data=?", (int(test_data),)).fetchone()[0]
        order = [1, 2, 3, 4]
        random.Random(self.seed + count // 4).shuffle(order)
        sequence = order[count % 4]
        self.db.execute("INSERT INTO participants VALUES (?,?,?,?)", (participant, sequence, self.clock(), int(test_data)))
        self.db.commit()
        return {"id": participant, "sequence": sequence, "test_data": int(test_data)}

    def begin_block(self, participant, block, context):
        if block not in {0, 1}:
            raise ValueError("There are exactly two blocks")
        row = self.db.execute("SELECT sequence FROM participants WHERE id=?", (participant,)).fetchone()
        if row is None:
            raise ValueError("Register consent before starting")
        if block and not self.db.execute("SELECT 1 FROM blocks WHERE participant=? AND block=0 AND questionnaire IS NOT NULL", (participant,)).fetchone():
            raise ValueError("Complete block 1 and questionnaire first")
        serialized = json.dumps(context, sort_keys=True)
        frozen = self.db.execute("SELECT value FROM config WHERE key='context'").fetchone()
        if frozen and frozen[0] != serialized:
            raise ValueError("Model, source and study policy were frozen for this study database")
        self.db.execute("INSERT OR IGNORE INTO config VALUES ('context',?)", (serialized,))
        condition, task_set = SEQUENCES[row[0]][block]
        existing = self.db.execute("SELECT * FROM blocks WHERE participant=? AND block=?", (participant, block)).fetchone()
        if existing and existing["questionnaire"] is not None:
            raise ValueError("This block is already complete")
        if not existing:
            self.db.execute("INSERT INTO blocks VALUES (?,?,?,?,?,?,NULL)", (participant, block, condition, task_set, serialized, self.clock()))
        self.db.commit()
        return {"condition": condition, "task_set": task_set, "block": block}

    def next_task(self, participant, block):
        current = self.db.execute("SELECT task_set,questionnaire FROM blocks WHERE participant=? AND block=?", (participant, block)).fetchone()
        if current is None or current["questionnaire"] is not None:
            return None
        completed = {r[0] for r in self.db.execute("SELECT task FROM trials WHERE participant=? AND block=? AND ended IS NOT NULL", (participant, block))}
        for task in tasks(current["task_set"]):
            if task["id"] not in completed:
                self.db.execute("INSERT OR IGNORE INTO trials(participant,block,task,started,monotonic_started) VALUES (?,?,?,?,?)",
                                (participant, block, task["id"], self.clock(), self.monotonic()))
                self.db.commit()
                return task
        return None

    def answer(self, participant, block, task_id, answer, *, skipped=False, model_session="", sample_offset=0, applied_mode="standard"):
        current = self.next_task(participant, block)
        if current is None or current["id"] != task_id or (not skipped and type(answer) is not bool):
            raise ValueError("Answer must target the current unfinished task")
        row = self.db.execute("SELECT monotonic_started FROM trials WHERE participant=? AND block=? AND task=?",
                              (participant, block, task_id)).fetchone()
        elapsed = self.monotonic() - row[0]
        if elapsed < 0:
            raise ValueError("Monotonic clock changed; mark the run interrupted")
        correct = int(not skipped and answer == (current["a"] + current["b"] >= current["threshold"]))
        self.db.execute("UPDATE trials SET ended=?,elapsed=?,answer=?,correct=?,skipped=?,model_session=?,sample_offset=?,applied_mode=? WHERE participant=? AND block=? AND task=?",
            (self.clock(), elapsed, None if skipped else int(answer), correct, int(skipped), model_session,
             int(sample_offset), applied_mode, participant, block, task_id))
        self.db.commit()

    def questionnaire(self, participant, block, ratings):
        if set(ratings) != set(DIMENSIONS) or any(type(v) not in (int, float) or not np.isfinite(v) or not 0 <= v <= 100 for v in ratings.values()):
            raise ValueError("Provide all six workload ratings in [0,100]")
        if self.next_task(participant, block) is not None:
            raise ValueError("Complete or explicitly skip all tasks before the questionnaire")
        row = self.db.execute("SELECT questionnaire FROM blocks WHERE participant=? AND block=?", (participant, block)).fetchone()
        if row is None or row[0] is not None:
            raise ValueError("Questionnaire missing block or already recorded")
        self.db.execute("UPDATE blocks SET questionnaire=? WHERE participant=? AND block=?",
                        (json.dumps(ratings), participant, block))
        self.db.commit()

    def close(self):
        self.db.close()


def analyze_study(path, output_dir):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    rows = db.execute("SELECT b.* FROM blocks b JOIN participants p ON p.id=b.participant WHERE p.test_data=0").fetchall()
    differences = []
    participants = sorted({r["participant"] for r in rows})
    for participant in participants:
        blocks = [r for r in rows if r["participant"] == participant and r["questionnaire"] is not None]
        if len(blocks) == 2:
            scores = {r["condition"]: float(np.mean(list(json.loads(r["questionnaire"]).values()))) for r in blocks}
            differences.append(scores["B"] - scores["A"])
    result = {"study_status": "not_conducted" if not participants else "collected_not_validated",
              "scope": "prerecorded ECG replay UX, not physiological benefit or clinical evidence",
              "participants_started": len(participants), "complete_pairs": len(differences),
              "incomplete_participants": len(participants) - len(differences), "test_data_excluded": True,
              "mean_workload_difference_B_minus_A": float(np.mean(differences)) if differences else None,
              "ci95": None}
    if len(differences) > 1:
        means = np.random.default_rng(42).choice(differences, (2000, len(differences)), replace=True).mean(axis=1)
        result["ci95"] = np.percentile(means, [2.5, 97.5]).tolist()
    db.close()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "study_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
