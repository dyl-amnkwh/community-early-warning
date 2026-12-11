# Seeing It Coming: Chronic Absenteeism, Place, and the Case for Earlier Support in DC Schools

*Dylan Amankwaah · Computational Social Justice Narrative · DC Community Early-Warning Prototype*

---

## 1. The Problem: Who Is Missing School, and Why

In the 2024–25 school year, **39.5% of DC public and public charter school students were chronically absent**, missing at least 10% of the school year. That rate barely moved from the year before (OSSE, 2025). The citywide figure also hides where the problem is concentrated. Schools in **Wards 5, 7, and 8**, which include the predominantly Black, lower-income neighborhoods east of the Anacostia River, already had the city's highest rates, between 39% and 47% (D.C. Policy Center, 2025a).

This project centers on students and families in DC's highest-need neighborhoods: places with high poverty, heavy rent burden, and many households with no car, no home internet, or limited English. Chronic absenteeism is often treated as a family failing. The evidence says otherwise. Nationally, low-income students were absent more before the pandemic, were hit harder during it, and have recovered more slowly. Since 2018–19, attendance gaps between low-income students and their wealthier peers have **widened in 23 of 27 states** studied (FutureEd, 2025). Absences pile up where families face barriers no attendance office can fix alone.

The injustice is a **timing problem built into the system**. Support usually arrives *after* a school's absenteeism shows up in public data, when students have already lost learning time. Community schools offer a better approach: integrated student supports, expanded learning, family engagement, and shared leadership. A major research review found that well-run community schools meet the federal standard for an evidence-based improvement strategy in high-poverty schools (Maier et al., 2017). The open question is whether data can show us **where to go first, and in time**.

Prediction carries its own risks. Algorithms learn from historical data and absorb the injustices recorded in it. A peer-reviewed study found that college success models wrongly predicted failure for Black and Hispanic students far more often than for White and Asian students, and common techniques for reducing bias did not close the gap (Gándara et al., 2024). Wisconsin's dropout early-warning system drew criticism for scoring middle schoolers partly on race and income (The Markup, 2023). Any tool built for marginalized neighborhoods has to answer to that record.

## 2. The Findings

I built a school-by-year panel of every DC public and charter school from 2021 to 2025, combining OSSE absenteeism rates with six 2023 American Community Survey indicators for 206 census tracts. The target was whether a school *not yet* in DC's highest-absence quarter would enter it the following year.

**Attendance history is the clearest warning sign.** Ranking schools by their current rate performed about as well as logistic regression, random forest, and XGBoost. In a backtest, reviewing the top 20% of unflagged schools **caught 23 of the 28 schools (82%)** that moved into the top quarter. A ranking a site coordinator can explain in one sentence is a strength for building community trust.

**The average hides a geographic divide.** OSSE reports a flat 39.5%, but need clusters strongly across the city: **24 hot-spot schools averaged 56% chronic absenteeism, against 17% for 24 cold-spot schools**, a gap of more than three to one. Hot spots are mostly DCPS schools in higher-poverty areas. On their own, neighborhood conditions explained about **17% of the variation** in absenteeism in census tracts the model had not seen (23% for DCPS, 7% for charters).

**Neighborhood data did not improve prediction, and that is a safeguard.** Adding it produced a gain that was statistically indistinguishable from zero, because a school's attendance already reflects its neighborhood. The tool therefore flags schools by what is happening at the school, not by where families live. Neighborhood data still tells us **what kind of support fits**.

**Accuracy is not equal across schools.** About **52% of listed DCPS schools** entered the top quarter, against **12% of listed charters**, and listed schools concentrated in higher-poverty tracts. Used to judge schools rather than help them, the list could deepen stigma.

### Bias Check

- **Student groups are invisible.** OSSE's school-level file covers all students only, so I cannot see whether Black students, English learners, students with disabilities, or students without stable housing are missed at higher rates *within* schools.
- **Charter families are poorly described.** Charters enroll students citywide, so the tract a charter sits in says little about its families. This likely explains the accuracy gap.
- **The measures have limits.** ACS values are one 2023 snapshot, with wider error in small tracts. Some schools could not be matched across datasets, OSSE's 2024–25 definition change makes year-to-year coding uneven, and pandemic-era data means only 28 schools moved, so the 82% figure is uncertain.

## 3. Advocacy and Recommendations

The data supports a shift **from reacting to absenteeism to offering support before it peaks.**

1. **Fund community school coordinators a year early.** The Deputy Mayor for Education and OSSE should use a transparent watch list each spring to offer coordinators, family liaisons, and partner services to schools *before* they enter the highest-absence quarter.
2. **Match support to neighborhood need.** Offer transportation help where many households lack a car, connectivity where homes lack internet, and interpreters where families have limited English, starting with the hot-spot clusters in Wards 5, 7, and 8.
3. **Publish school-level attendance by student group.** OSSE should release privacy-protected subgroup data so fairness can be audited by race, disability, English-learner status, and housing status.
4. **Govern the algorithm.** Use any list only to *offer* support, never for ratings or penalties. Keep it explainable, audit its accuracy by sector and ward every year, and review it with site coordinators and families.
5. **Fix the charter blind spot.** Describe charter communities by students' aggregated home neighborhoods, not the school's address.

## 4. The Human Cost of Waiting

Every hot-spot dot is a school where more than half the students miss a month or more each year. In DC, **7 in 10 graduates with satisfactory attendance enrolled in postsecondary education, compared with 3 in 10 graduates with profound chronic absence** (D.C. Policy Center, 2025b). Each year we wait for absenteeism to appear in the data, another group of students in DC's most underserved neighborhoods falls behind. The evidence shows we can see it coming. What remains is the will to act early, and to send help where it is meant to go.

---

## References

D.C. Policy Center. (2025a). *Chart of the week: Schools in Wards 1 and 4 have larger increases in chronic absenteeism as of midyear reporting*. https://www.dcpolicycenter.org/?p=12219

D.C. Policy Center. (2025b). *Chronic absenteeism shifted who it affects and when it escalates*. https://www.dcpolicycenter.org/publications/chronic-absenteeism-shifted-who-it-affects-and-when-it-escalates/

FutureEd. (2025). *Chronic absenteeism by income, English learner status, and race*. Georgetown University. https://www.future-ed.org/chronic-absenteeism-by-income-english-learner-status-and-race/

Gándara, D., Anahideh, H., Ison, M., & Picchiarini, L. (2024). Inside the black box: Detecting and mitigating algorithmic bias across racialized groups in college student-success prediction. *AERA Open, 10*(1), 1–15. https://doi.org/10.1177/23328584241258741

Maier, A., Daniel, J., Oakes, J., & Lam, L. (2017). *Community schools as an effective school improvement strategy: A review of the evidence*. Learning Policy Institute. https://learningpolicyinstitute.org/product/community-schools-effective-school-improvement-report

Office of the State Superintendent of Education. (2025). *District of Columbia attendance report: School year 2024–25*. https://osse.dc.gov/sites/default/files/dc/sites/osse/page_content/attachments/2024-25%20Attendance%20Report.pdf

The Markup. (2023, April 27). *Takeaways from our investigation into Wisconsin's racially inequitable dropout algorithm*. https://themarkup.org/the-breakdown/2023/04/27/takeaways-from-our-investigation-into-wisconsins-racially-inequitable-dropout-algorithm

*Analysis data: OSSE DC School Report Card (2021–2025); U.S. Census Bureau ACS 5-year estimates (2023), Census Geocoder, and tract boundary files; DC Open Data school locations.*
