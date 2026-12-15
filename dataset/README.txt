Facebook Target Post IDs for DuST

Related paper
DuST: Dual-Stage Tuning of LLMs for Next-Post-Topic Prediction in Social Media Bots
Journal of Computer Science and Technology
Paper DOI: 10.1007/s11390-026-6174-0

Contents
DuST_post_ids.json is a UTF-8 JSON object containing 3,691 distinct Facebook post IDs, one for each prediction target. Its three arrays follow the instance order within each experimental split.

Key       Split          Number of target post IDs
train     Training                           2,209
valid     Validation                           738
test      Test                                 744

Read each ID as a string of 15 to 17 digits to preserve its exact value. Each string contains the numeric post identifier without an account prefix.

Access and limitations
The authors provide only the target post IDs and their split assignments. This release excludes post text, account IDs, usernames, URLs, hashtags, posting histories and candidate lists. It does not reconstruct the full experimental inputs or the original snapshot.

Readers may independently look up posts on Facebook subject to applicable platform terms and access permissions. An ID alone may be insufficient to locate a post. Availability and visibility may change. Post IDs can link to posts and their authors. No rights to the underlying Facebook content are granted by this release.
