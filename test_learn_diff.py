# -*- coding: utf-8 -*-
from app.training.rule_extractor import is_valid_replacement, is_valid_compound
from difflib import SequenceMatcher
import re

our_text = "ហេតុ អ្វី ពិភព លោក ទាំង មូល កំពុង មាន ការ ព្រួយបារម្ភ ទៅ លើ ច្រក សមុទ្រ រហូត មក 。 សួស្ដី អ្នក ទាំងអស់គ្នា ក្នុង ពេល ដែល ជំនួស រវាង សហរដ្ឋ អាមេរិក និង អារម្មណ៍ កំពុង បន្ត កើន ឡើង ការ យក ចិត្ត ទុក ដាក់ របស់ ពិភព លោក បាន ផ្ដោត ទៅ លើ ច្រក សមុទ្រ ហូរមុខ ផង ដែរ 。 ច្រក សមុទ្រ Hormuz នេះ គឺ ជា ផ្លូវ ដឹក ជញ្ជូន ប្រេង ដ៏ សំខាន់ បំផុត ពិភព លោក ដោយ មាន ប្រេង និង ឧស្មាន់ រាប់ លាន ប៉ារ៉ាល ឆ្លង ជា រៀងរាល់ ថ្ងៃ 。 តាម របាយការណ៍ ចុង ក្រោយ ការ កើន ឡើង នៃ ភាព តានតឹង ក្នុង តំបន់ បាន ធ្វើ ឱ្យកប៉ាល់ ដឹក ទំនិញ និង កប៉ា ដឹក ប្រ មួយចំនួន កាត់ បន្ថយ ឬ ពន្យារ ពេល ការ ធ្វើ ដំណើរ ឆ ច្រក សមុទ្រ Hormuz ដោយ សារក្ត សុវត្ថិភាព អ្នក វិភាគ បាន ព្រមាន ថា ប្រសិនបើ ការ ដឹក ជញ្ជូន តាម សមុទ្រ នេះ រង ការ រំខាន កាន់តែ ខ្លាំង វា អាច ប៉ះពាល់ ដល់ ការ ផ្គត់ផ្គង់ ប្រេង និង អាច ធ្វើ ឲ្យ តម្លៃ ប្រេងសាំង លើ ពិភព លោក កើន ឡើង យ៉ាង ខ្លាំង 。 នោះ ហើយ ជា មូលហ ដែល ប្រទេស ជាច្រើន កំពុង តាមដាន ស្ថានការ នេះ យ៉ាង ជិតស្និទ្ធ ព្រោះ វា មិន ត្រឹមតែ ជា បញ្ហា សន្តិសុខ ប៉ុណ្ណោះ ទេ ប៉ុន្តែ ថែម ទាំង ប៉ាវ អាច ប៉ះពាល់ ដល់ សេដ្ឋកិច្ច ពិភព លោក ផង ដែរ 。 តើអ្នក ទាំងអស់គ្នា គិត ថា ជម្លោះ នេះ នឹង បន្ត ប៉ះពាល់ ដល់ សេដ្ឋកិច្ច លោក ដែរ ឬ ទេ 。 កុំ ភ្លេច ចែករំលែក មតិ យោបល់ អ្នក ទាំងអស់គ្នា នៅ ខាង"

correct_text = """ហេតុអ្វីពិភពលោកទាំងមូលកំពុងមានការព្រួយបារម្ភអំពីច្រកសមុទ្រ Hormuz?
សួស្តីអ្នកទាំងអស់គ្នា!
ក្នុងពេលដែលជម្លោះរវាងសហរដ្ឋអាមេរិក និងអ៊ីរ៉ង់ កំពុងបន្តកើនឡើង ការយកចិត្តទុកដាក់របស់ពិភពលោកបានផ្តោតទៅលើច្រកសមុទ្រ Hormuz ផងដែរ។
ច្រកសមុទ្រ Hormuz នេះ គឺជាផ្លូវដឹកជញ្ជូនប្រេងដ៏សំខាន់បំផុតមួយនៅលើពិភពលោក ដោយមានប្រេង និងឧស្ម័នរាប់លានបារ៉ែល ឆ្លងកាត់ជារៀងរាល់ថ្ងៃ។
តាមរបាយការណ៍ចុងក្រោយ ការកើនឡើងនៃភាពតានតឹងក្នុងតំបន់ បានធ្វើឱ្យកប៉ាល់ដឹកទំនិញ និងកប៉ាល់ដឹកប្រេងមួយចំនួន កាត់បន្ថយ ឬពន្យារពេលការធ្វើដំណើរឆ្លងកាត់ច្រកសមុទ្រ Hormuz ដោយសារក្តីបារម្ភអំពីសុវត្ថិភាព។
អ្នកវិភាគបានព្រមានថា ប្រសិនបើការដឹកជញ្ជូនតាមសមុទ្រនេះរងការរំខានកាន់តែខ្លាំង វាអាចប៉ះពាល់ដល់ការផ្គត់ផ្គង់ប្រេង និងអាចធ្វើឱ្យតម្លៃប្រេងសាំងនៅលើពិភពលោកកើនឡើងយ៉ាងខ្លាំង។
នោះហើយជាមូលហេតុដែលប្រទេសជាច្រើនកំពុងតាមដានស្ថានការណ៍នេះយ៉ាងជិតស្និទ្ធ ព្រោះវាមិនត្រឹមតែជាបញ្ហាសន្តិសុខប៉ុណ្ណោះទេ ប៉ុន្តែថែមទាំងអាចប៉ះពាល់ដល់សេដ្ឋកិច្ចពិភពលោកផងដែរ។
តើអ្នកទាំងអស់គ្នាគិតថា ជម្លោះនេះនឹងបន្តប៉ះពាល់ដល់សេដ្ឋកិច្ចពិភពលោកដែរឬទេ?
កុំភ្លេចចែករំលែកមតិយោបល់របស់អ្នកទាំងអស់គ្នានៅខាងក្រោម។"""

def _norm(s):
    return re.sub(r'\s+', '', s)

def _build_pos_map(text):
    mapping = []
    for i, ch in enumerate(text):
        if not ch.isspace():
            mapping.append(i)
    return mapping

def map_stripped_index_to_original(stripped_idx, pos_map):
    if stripped_idx == 0:
        return 0
    if stripped_idx >= len(pos_map):
        return pos_map[-1] + 1
    return pos_map[stripped_idx]

def align_sentences(our_arr, corr_arr):
    n, m = len(our_arr), len(corr_arr)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    parent = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sim = SequenceMatcher(None, our_arr[i-1].replace(' ', ''), corr_arr[j-1].replace(' ', '')).ratio()
            score1 = dp[i-1][j-1] + sim
            score2 = dp[i-1][j]
            score3 = dp[i][j-1]
            best = max(score1, score2, score3)
            dp[i][j] = best
            if best == score1:
                parent[i][j] = (i-1, j-1, True)
            elif best == score2:
                parent[i][j] = (i-1, j, False)
            else:
                parent[i][j] = (i, j-1, False)
    aligned = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and parent[i][j] is not None:
            pi, pj, matched = parent[i][j]
            if matched:
                aligned.append((our_arr[i-1], corr_arr[j-1]))
                i, j = pi, pj
            elif pi == i - 1:
                aligned.append((our_arr[i-1], ''))
                i = pi
            else:
                aligned.append(('', corr_arr[j-1]))
                j = pj
        elif i > 0:
            aligned.append((our_arr[i-1], ''))
            i -= 1
        else:
            aligned.append(('', corr_arr[j-1]))
            j -= 1
    aligned.reverse()
    return aligned

our_sentences = [s.strip() for s in re.split(r'[។。?!\n]', our_text) if s.strip()]
correct_sentences = [c.strip() for c in re.split(r'[។。?!\n]', correct_text) if c.strip()]

aligned = align_sentences(our_sentences, correct_sentences)
all_diffs = []

for o_sent, c_sent in aligned:
    if not o_sent or not c_sent:
        continue
    o_stripped = _norm(o_sent)
    c_stripped = _norm(c_sent)
    o_words = o_sent.split()

    # Map each word index to its [start_char_idx_in_stripped, end_char_idx_in_stripped)
    word_stripped_spans = []
    pos_map = _build_pos_map(o_sent)

    # We want to find stripped char indices for each word
    word_idx = 0
    pos = 0 # character pos in o_sent
    for w in o_words:
        while pos < len(o_sent) and o_sent[pos].isspace():
            pos += 1
        w_start_orig = pos
        w_end_orig = pos + len(w)

        # find matching stripped indices
        w_start_stripped = None
        w_end_stripped = None
        for i, orig_pos in enumerate(pos_map):
            if orig_pos >= w_start_orig and w_start_stripped is None:
                w_start_stripped = i
            if orig_pos < w_end_orig:
                w_end_stripped = i + 1

        word_stripped_spans.append((w_start_stripped, w_end_stripped))
        pos = w_end_orig

    # Run SequenceMatcher
    matcher = SequenceMatcher(None, o_stripped, c_stripped)
    matching_blocks = matcher.get_matching_blocks()

    # Helper to map index in o_stripped to c_stripped
    def map_idx(x):
        # find matching block
        for sb, db, length in matching_blocks:
            if sb <= x < sb + length:
                return db + (x - sb)
        # Interpolate between matching blocks
        prev_sb, prev_db = 0, 0
        for sb, db, length in matching_blocks:
            if sb > x:
                # interpolate between prev and this
                ratio = (x - prev_sb) / (sb - prev_sb) if sb - prev_sb > 0 else 0
                return int(prev_db + ratio * (db - prev_db))
            prev_sb, prev_db = sb + length, db + length
        return prev_db

    # For each mismatch block, identify which STT words are affected
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == 'equal':
            continue

        # Find which STT words are fully or partially in this mismatch range [i1:i2]
        affected_word_indices = []
        for idx, (ws, we) in enumerate(word_stripped_spans):
            if ws is None or we is None:
                continue
            # if the word overlaps with the mismatch range
            if not (we <= i1 or ws >= i2):
                affected_word_indices.append(idx)

        if not affected_word_indices:
            continue

        # Expand character range to match full STT word boundaries
        min_word_idx = min(affected_word_indices)
        max_word_idx = max(affected_word_indices)

        i1_expanded = word_stripped_spans[min_word_idx][0]
        i2_expanded = word_stripped_spans[max_word_idx][1]

        # Map the expanded i1 and i2 to correct stripped indices
        j1_mapped = map_idx(i1_expanded)
        j2_mapped = map_idx(i2_expanded)

        bad_seq = o_stripped[i1_expanded:i2_expanded]
        good_seq = c_stripped[j1_mapped:j2_mapped]

        if not bad_seq or not good_seq:
            continue

        affected_words = o_words[min_word_idx:max_word_idx + 1]
        affected_text = " ".join(affected_words)

        if len(bad_seq) > 12 or len(good_seq) > 12:
            continue  # skip large alignments

        if len(affected_words) == 1:
            rule_type = "WORD_REPLACEMENT"
            key = affected_words[0]
            value = good_seq
            if not is_valid_replacement(key, value):
                continue
        else:
            rule_type = "COMPOUND"
            key = tuple(affected_words)
            value = good_seq
            if len(key) >= 2 and not is_valid_compound((key[0], key[1], value)):
                continue

        all_diffs.append({
            'rule_type': rule_type,
            'affected_text': affected_text,
            'key': key,
            'value': value
        })

print(f"Extracted {len(all_diffs)} rules:")
for d in sorted(all_diffs, key=lambda x: str(x['key'])):
    print(f"  {d['rule_type']}: {d['key']} -> {d['value']}")
