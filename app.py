import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Transaction Monitor', layout='wide')

# ===========================================================================
# PROTECTION 2 — the model artifact.
# Load once. If it cannot be loaded, say so in business terms and stop:
# no scoring UI, no implication that anything was checked.
# ===========================================================================
def load_bundle(path='model.joblib'):
    try:
        bundle = joblib.load(path)
    except FileNotFoundError:
        return None, (f"`{path}` is not in the app's working directory, so no "
                      "transaction can be scored. Re-run the training notebook "
                      "(Step 1), download `model.joblib`, and upload it next to "
                      "`app.py`. Then reload this page.")
    except Exception as e:
        return None, ("`model.joblib` exists but could not be read. This is usually a "
                      "scikit-learn version mismatch between the notebook that created "
                      f"it and this environment. Detail: {e!r}. Re-run the training "
                      "notebook with the versions pinned in `requirements.txt`, then "
                      "re-upload the file.")
    if not isinstance(bundle, dict) or not {'model', 'history_scores', 'features'} <= set(bundle):
        return None, ("`model.joblib` is missing one of the keys it must contain "
                      "('model', 'history_scores', 'features'). It is probably an old "
                      "or partial artifact. Re-run the training notebook to rebuild it.")
    return bundle, None


bundle, load_error = load_bundle()
if load_error:
    st.error("**Screening is unavailable — nothing has been checked.** " + load_error)
    st.info("Do not treat the absence of flags as evidence that any transaction is "
            "clean. Until the model loads, route the batch to manual review, or fix "
            "the artifact and reload.")
    st.stop()

model = bundle['model']
history_scores = bundle['history_scores']
features = bundle['features']

# ===========================================================================
# PROTECTION 1 — input validation.
# A row that cannot be scored is reported as NOT CHECKED, never as OK.
# ===========================================================================
REQUIRED = ['amount', 'customer_typical_amount', 'transactions_last_hour',
            'minutes_since_previous', 'account_age_days']


def bad_number(x):
    return (x is None
            or not isinstance(x, (int, float, np.integer, np.floating))
            or not np.isfinite(x))


def validate(amount, typical, last_hour, gap, age):
    problems = []
    if bad_number(amount) or amount <= 0:
        problems.append(f"amount={amount!r} must be a positive number "
                        "(refunds and negatives cannot be scored by this model)")
    if bad_number(typical) or typical <= 0:
        problems.append(f"customer_typical_amount={typical!r} must be a positive "
                        "number (the model needs it to compute amount/typical)")
    if bad_number(last_hour) or last_hour < 0:
        problems.append(f"transactions_last_hour={last_hour!r} must be >= 0")
    if bad_number(gap) or gap < 0:
        problems.append(f"minutes_since_previous={gap!r} must be >= 0")
    if bad_number(age) or age < 0:
        problems.append(f"account_age_days={age!r} must be >= 0")
    return problems


def score(amount, typical, last_hour, gap, age):
    """(score, None) on success; (None, reason) if the row cannot be scored reliably."""
    problems = validate(amount, typical, last_hour, gap, age)
    if problems:
        return None, '; '.join(problems)
    row = pd.DataFrame([{
        'log_amount': np.log1p(amount),
        'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour,
        'log_gap': np.log1p(gap),
        'log_age': np.log1p(age),
    }])[features]
    try:
        s = float(-model.score_samples(row)[0])
    except Exception as e:
        return None, f"the model rejected the row ({e!r})"
    if not np.isfinite(s):
        return None, "the model returned a non-finite score"
    return s, None


st.title('Transaction Monitor')
st.write('Each new transaction is scored by Isolation Forest. If the score is above '
         'the cutoff, it goes to review. A transaction the app cannot score is '
         'reported as **not checked** — never as OK.')

pct = st.sidebar.slider('Send this share of transactions to review (%)', 1, 10, 4)
cutoff = float(np.percentile(history_scores, 100 - pct))
st.sidebar.write(f'Score cutoff: **{cutoff:.3f}**')
st.sidebar.caption('The cutoff is set from past transactions: a transaction scoring '
                   f'above it is more unusual than the top {pct}% of history. It is a '
                   'rank against history, not a probability of fraud.')

tab1, tab2 = st.tabs(['Check one transaction', 'Live stream'])

# ---- tab 1 ----
with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input('Amount ($)', min_value=1.0, value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", min_value=1.0, value=50.0)
    last_hour = c1.number_input('Transactions in the last hour', min_value=0, value=1)
    gap = c2.number_input('Minutes since previous transaction', min_value=0.0, value=120.0)
    age = c2.number_input('Account age (days)', min_value=0, value=700)

    if st.button('Score this transaction'):
        s, reason = score(amount, typical, last_hour, gap, age)
        if reason:
            st.error(f"**Not checked.** This transaction cannot be scored: {reason}.")
            st.info("Nothing has been decided about this transaction. Correct the "
                    "input and score it again, or send it to a human reviewer. "
                    "Do not read this as OK.")
        else:
            if s > cutoff:
                st.error(f'REVIEW  (score {s:.3f}, cutoff {cutoff:.3f})')
            else:
                st.success(f'NOT UNUSUAL  (score {s:.3f}, cutoff {cutoff:.3f})')
            st.write(f'This is more unusual than '
                     f'{(history_scores < s).mean() * 100:.0f}% of past transactions.')
            st.caption("Score is a rank against history. A low score means the "
                       "transaction does not resemble past anomalies; it does not "
                       "mean the transaction is safe.")

# ---- tab 2 ----
with tab2:
    st.write('Press the button. The app receives the new transactions one at a time '
             'and scores each as it arrives. Rows that cannot be scored are listed '
             'separately and are never reported as OK.')

    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]

    # Everything below here only executes when the button is clicked.
    if st.button('Start the stream'):
        # --- guard: the file itself ---
        try:
            stream = pd.read_csv('new_transactions.csv')
        except FileNotFoundError:
            st.error("`new_transactions.csv` is not in the app's working directory. "
                     "Upload it next to `app.py` and reload. **No transaction has "
                     "been checked.**")
            st.stop()
        except Exception as e:
            st.error(f"`new_transactions.csv` could not be read ({e!r}). "
                     "**No transaction has been checked.**")
            st.stop()

        missing = [c for c in REQUIRED + ['transaction_id'] if c not in stream.columns]
        if missing:
            st.error("`new_transactions.csv` is missing required column(s): "
                     + ', '.join(f'`{c}`' for c in missing)
                     + ". **No transaction has been checked.** Fix the export (or map "
                       "the columns to the expected names) and reload.")
            st.stop()

        box = st.empty()
        counts = st.empty()
        st.subheader('Sent to review')
        table = st.empty()
        st.subheader('Not checked — cannot be scored')
        problems_table = st.empty()

        flagged, unscored = [], []

        for i, r in stream.iterrows():
            tid = r['transaction_id']
            try:
                vals = [float(r[k]) for k in REQUIRED]
                s, reason = score(*vals)
            except (TypeError, ValueError) as e:
                s, reason = None, f"non-numeric value ({e!r})"

            if s is None:
                unscored.append({'id': tid, 'reason': reason})
                box.warning(f"{tid}: **NOT CHECKED** — {reason}")
                problems_table.dataframe(pd.DataFrame(unscored), hide_index=True)
            else:
                msg = f"{tid}: ${vals[0]:.2f}  score {s:.3f}"
                if s > cutoff:
                    flagged.append({'id': tid, 'amount': r['amount'],
                                    'typical': r['customer_typical_amount'],
                                    'last_hour': r['transactions_last_hour'],
                                    'score': round(s, 3)})
                    box.error(msg + '  ->  REVIEW')
                else:
                    box.info(msg + '  ->  ok (not unusual)')
                if flagged:
                    table.dataframe(pd.DataFrame(flagged), hide_index=True)

            counts.write(f'Received **{i + 1}** of {len(stream)}.  '
                         f'Sent to review: **{len(flagged)}**.  '
                         f'Not checked: **{len(unscored)}**.')
            time.sleep(pause)

        # --- end-of-run verdict ---
        if unscored:
            st.warning(f"**{len(unscored)} transaction(s) were not checked.** They are "
                       "unscored, not clean. Route them to a human reviewer, or fix the "
                       "source data and re-run. Do not treat them as OK.")
            st.dataframe(pd.DataFrame(unscored), hide_index=True)
        else:
            st.success(f'Done. {len(flagged)} transactions were sent to review; '
                       'every row in the file was scored.')

        # --- answer key, if present ---
        if 'needs_review' in stream.columns:
            answer = (stream.drop_duplicates('transaction_id')
                            .set_index('transaction_id')['needs_review'])
            answer = pd.to_numeric(answer, errors='coerce')

            # labelled positives, whether or not the model saw them
            positives = set(answer[answer == 1].index)
            flagged_ids = {f['id'] for f in flagged}
            unscored_ids = {u['id'] for u in unscored}
            ok_ids = set(stream['transaction_id']) - flagged_ids - unscored_ids

            hits         = len(positives & flagged_ids)
            missed_ok    = len(positives & ok_ids)        # the data-visible gap
            missed_unsc  = len(positives & unscored_ids)

            st.write(f'Flagged and needed review: **{hits}** of **{len(flagged)}** flagged.')
            st.write(f'Labelled positives in this file: **{len(positives)}**.')
            st.write(f'Recall ceiling implied by these features: '
                     f'**{hits} / {len(positives)}**.')
            if missed_ok:
                st.warning(
                    f'**{missed_ok} labelled positive(s) scored below the cutoff and were '
                    'shown as NOT UNUSUAL.** These are known review cases whose five feature '
                    'values are indistinguishable from normal traffic — this app cannot '
                    'catch them with the current inputs. They will require a different '
                    'signal (device, merchant, location) or a manual sweep. Do not read '
                    'NOT UNUSUAL as verified safe.'
                )
            if missed_unsc:
                st.warning(
                    f'{missed_unsc} labelled positive(s) were in the *not checked* list; '
                    'they are unscored, not clean.'
                )
