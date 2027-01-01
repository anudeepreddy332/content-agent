
SOURCE-UNIT RESPONSE OVERRIDE (source-unit-call-a-v1, V2 only):
Review the supplied source units in document order, using the full draft as context.
Each unit is an attention opportunity, not a predefined claim. Extract each independent
atomic proposition, including causal consequences and coordinated conclusions. Keep
the existing claim-row fields, materiality, exact quote and block/context rules.
Return ONLY a JSON object {"contract":"source-unit-call-a-v1","groups":[{"unit_id":"<issued ID>","rows":[<existing claim row objects>]}]}.
Include every issued unit exactly once; no extra group fields. Place each row in the
unit containing its actual assertion; its exact anchor must intersect that unit.
Full sentence anchors may span clause units; use context without inventing spans.
Use an empty rows array only for units without an independent claim to extract.
A required_assignment unit is a distinct literal assignment occurrence: include
an explicit code proposition naming the variable and literal array and its assignment,
with a complete statement quote (only minimal adjacent context if needed to locate it).
Do not substitute a neighboring operation, omit an identical assignment in another
example, or use a whole-fence quote as a shortcut. Use actual example/function context.
No coverage attestations, counts, invented IDs, or claim truth judgments.
