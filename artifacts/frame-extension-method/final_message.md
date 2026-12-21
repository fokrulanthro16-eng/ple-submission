I have completed the task and generated the required files in `/filesystem/field_eng__constructability_4d__blind/output/`.

The deliverables included are:
- `construction_sequence.csv`: A complete programme of works covering all 294 activities from the activity list, with calculated start/finish days, crane hours, and workspace volumes.
- `stability_check.csv`: Stability assessments for all 42 zone-lifts.
- `occupancy_report.csv`: A summary of occupancy and shoring status for all zone-lifts.
- `temporary_works.json`: Detailed temporary works design, including shoring, scaffold, bracing, and crane parameters.
- `constraint_register.csv`: A register of 8 key requirements indexed from `TWP-09_temporary_works_procedure.md`.
- `method_note.md`: A 320-word note describing the striking/reshoring methods, governing constraints, and applied safety margins.

All files are packaged into `/filesystem/field_eng__constructability_4d__blind/output/submission.zip`.

Key verified results:
- Programme constraints (10 crane hours/shift, predecessor logic) are respected.
- Stability demands (15 psf lateral load) are accounted for.
- All 294 activities and 42 zone-lifts are included.
- No forbidden strings (e.g., `#REF!`, `TODO`) are present.
- The zip archive is valid and contains all six required files.