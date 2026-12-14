# Hand-labelled claim lists

One file per paper, `<paper_id>.json`, listing every scalar result the paper
states. `scripts/score_extraction.py` measures target extraction against it.

Write it from the PDF, without looking at any `reproduction_matrix.json` or at
`eval/external_grader/rubrics/`: a list copied from the pipeline's own output
would score that output as complete.

```json
{
  "paper_id": "example",
  "status": "approved",
  "approved_by": "your name",
  "claims": [
    {
      "id": "decay-u",
      "quantity": "coefficient of u in the fitted du/dt equation",
      "setting": "coupled decay example, Table 2",
      "value": -4.0,
      "quantity_patterns": ["coefficient of u\\b", "du/dt"],
      "setting_patterns": ["decay"],
      "value_tolerance": 0.001
    }
  ]
}
```

- One claim per number. "All coefficients to within 1%" is one claim per coefficient.
- `quantity_patterns` (regular expressions, case ignored) must all appear in the
  target's own claim text. `setting_patterns` may also appear in the parent claim
  or source location.
- `value` is the paper's number, or `null` for a claim with no number.
- `value_tolerance` is relative and defaults to 0.001.
- `also_accept` (optional) lists the same number in another unit, for a table
  printed with a scale factor or in percent.
- The scorer refuses a file whose `status` is not `"approved"` or that has no
  `approved_by`. Use `"status": "draft"` for anything not yet checked by a person.
