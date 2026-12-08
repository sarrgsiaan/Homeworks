# Homework 3 — Survival Analysis

## Final Report

Five parametric Accelerated Failure Time (AFT) models were
estimated using a telecommunications dataset containing 1,000
customers, of whom 274 had churned and 726 were right-censored.
The Log-Normal model was selected because it achieved the lowest
AIC (2950.73) and BIC (3048.89), while maintaining a concordance
index of 0.7883. Its relatively simple structure and interpretable
coefficients also make it suitable for managerial decisions.
Backward feature selection using likelihood-ratio tests at the
5% significance level reduced the number of predictors from
18 to 8. The final model achieved an improved AIC of 2944.20,
BIC of 2993.28, and concordance index of 0.7810. Holding other
variables constant, each additional year of age and residential
stability was associated with approximately 4% longer customer
lifetime, while married customers had 56% longer modeled
lifetimes than unmarried customers. Compared with Basic service,
E-service, Plus service and Total service were associated with
179%, 128% and 175% longer lifetimes, respectively. Internet
and voice subscriptions were associated with 57% and 37%
shorter lifetimes. These relationships represent statistical
associations rather than causal effects.

Customer value was defined using expected discounted remaining
profit over a 60-month horizon, assuming a monthly profit of
$30 per customer and an annual discount rate of 10%. The 726
active customers had a combined remaining CLV of $846,735.76
and an average CLV of $1,166.30. Plus service was the most
valuable service category, with an average CLV of $1,246.10
and total CLV of $295,325.25. Customers aged 60 and above
had the highest average CLV among age groups ($1,348.01),
while customers with 61–72 months of tenure had an average
CLV of $1,308.96. Assuming the dataset represents the
population, approximately 71 customers are expected to churn
within the next year. Using a 15% annual churn probability
threshold, 157 subscribers were identified as at risk, with
a combined remaining CLV of $139,832.18. An annual retention
budget of $3,925 is proposed, assuming a campaign cost of
$25 per targeted subscriber and a relative churn reduction
of 25%, potentially preventing approximately nine churns.
Recommended retention strategies include improving customer
onboarding, investigating internet service quality, offering
personalized incentives and improving Basic service packages.
Campaign effectiveness should be evaluated through controlled
experiments. Since actual profitability and campaign costs
are unavailable, these financial results are illustrative.
Long-term survival extrapolation, imperfect calibration and
in-sample model evaluation should also be considered when
interpreting the results.
