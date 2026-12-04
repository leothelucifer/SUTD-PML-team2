# Postman demo for the scoring Lambda

Files
- `sepsis-lambda.postman_collection.json`: 4 folders, about 35 requests, each with test assertions.
- `sepsis-lambda.postman_environment.json`: `base_url` (already set), region, and three empty secret slots for AWS keys.
- `test-data.json`: the same synthetic stays as plain JSON, for copy and paste or the Collection Runner.

All patients are invented. No real patient data is in these files.

## Set up (2 minutes)
1. Postman > Import > select the collection and the environment file.
2. Choose the environment "Sepsis Lambda (ap-southeast-2)" at the top right.
3. Pick the auth that matches your function URL:
   - Auth type NONE (public): open the collection > Authorization > set "No Auth".
   - Auth type AWS_IAM: leave the collection on AWS Signature. Put your access key, secret key and (for temporary credentials) session token into the environment's current values. Never commit them. Service is `lambda`.
4. Send `GET /health` first. 200 with `"status": "ok"` means the URL, auth and model are all working. A 403 means the auth does not match the function URL setting.

## What is in the collection
1. Health and model: `/health`, `/model`.
2. `/score`: one stay, every hour scored. Nine stays: stable 12 h and 24 h, deteriorating 12 h and 24 h, elderly with falling blood pressure, young with fever, a single admission hour, sparse vitals with gaps, and explicit nulls.
3. `/predict`: a ward of 8 stays in one call, then each stay alone.
4. Error cases, each expecting 422: `SepsisLabel` in the input, unknown field, missing `ICULOS`, impossible heart rate (900), a string instead of a number, bad `patient_id`, empty `stays`, empty `hours`, duplicate `patient_id`, `/score` without hours. Plus an unknown route.

## What the tests check, and what they do not
They check status codes, field names, and that every probability is between 0 and 1. They do not assert that a "deteriorating" stay raises an alert, because that depends on the served model and its threshold. Look at the Postman console (View > Show Postman Console) to see each stay's probability and tier, and judge whether the ordering looks sensible (stable stays should score lower than deteriorating ones).

## Notes
- Send hours from `ICULOS` 1 upward. Labs are mostly null on purpose, as in the real data.
- `/predict` accepts up to 64 stays and 8000 hours in total per call.
- With an alert ledger configured, a repeated `/score` or `/predict` for the same `patient_id` will not fire the same alert twice (the `new_alert` flag stays false). Change the `patient_id` to see a fresh alert.
