"""Self-authored synthetic eval probe for the agentic heads.

Honesty note: these sentences were authored for this probe and their
surface forms do not appear in the runtime modules or the training
templates (a test checks that), but cue lexemes necessarily overlap
with lexicon.py and the trained head's synthetic distribution -- a
hybrid can only fire on constructions it knows, and the probe author
is the system author. Accuracy here is a construction/regression
probe, NOT held-out or real-world evidence. No real user utterances
were used. Reference date: 2026-12-14 (Monday).

Run: python3 -m agentic_heads.eval_probe
"""
import time
from datetime import date

from . import analyze_agentic, classify_clause

REF = date(2026, 12, 14)

SINGLE_CASES = [
    # reminder
    ("bikal bela osudh khawar kotha mone koriye dis", "reminder"),
    ("sokal choytay alarm dao amake", "reminder"),
    ("please remind me about the dentist visit", "reminder"),
    ("passport ta nite bhule jeyo na", "reminder"),
    ("কাল সকালে মনে করিয়ে দিও অফিসের কথা", "reminder"),
    ("bill deyar sesh tarikh janiye dio amake", "reminder"),
    ("don't forget to call your mother tonight", "reminder"),
    ("ghum theke jagiye dio fajorer age", "reminder"),
    ("reminder set koro agami shukrobarer jonno", "reminder"),
    ("মিটিংয়ের কথা ভুলে যেও না", "reminder"),
    ("wake me up before the train leaves", "reminder"),
    ("exam er routine ta mone rekho", "reminder"),
    ("taka ferot deyar din mone koriye dao", "reminder"),
    ("remind koro amake dupurer por", "reminder"),
    ("চাবিটা নিতে ভুলে যাবেন না", "reminder"),
    ("bazarer list ta janiye dao sondhay", "reminder"),
    ("set a reminder for the rent payment", "reminder"),
    ("ma ke phone korar kotha mone koriye dio", "reminder"),
    ("অ্যালার্ম দাও ভোর পাঁচটায়", "reminder"),
    ("train dhorar age mone koriye dis", "reminder"),
    # task
    ("hisab er khata ta ajkei shesh korte hobe", "task"),
    ("bikale bank theke statement ante hobe", "task"),
    ("form ta puron kore joma dite hobe", "task"),
    ("need to renew the trade licence this month", "task"),
    ("রিপোর্টটা লিখতে হবে আজ রাতে", "task"),
    ("dokane giye stock check korte hobe", "task"),
    ("have to visit the hospital tomorrow morning", "task"),
    ("chithi ta post office e pathate hobe", "task"),
    ("porikkhar jonno porte hobe mon diye", "task"),
    ("বাজারে যেতে হবে সন্ধ্যার আগে", "task"),
    ("must submit the assignment by friday", "task"),
    ("ghore ranna korte hobe mehman asbe", "task"),
    ("gari ta servicing e dite hobe", "task"),
    ("কাজটা শেষ করতে হবে দুপুরের মধ্যে", "task"),
    ("passport office e jete hobe agamikal", "task"),
    ("file gulo sajiye rakhte hobe almari te", "task"),
    ("need to call the supplier about delivery", "task"),
    ("osudh kinte hobe pharmacy theke", "task"),
    ("হিসাবটা দেখতে হবে মাস শেষে", "task"),
    ("bari bhara dite hobe ei soptahe", "task"),
    # commitment
    ("ami agamikal sokale taka ta diye dibo", "commitment"),
    ("kotha dilam, somoy moto pouche jabo", "commitment"),
    ("i will bring the documents tomorrow", "commitment"),
    ("আমি কালকে বইটা ফেরত দিব", "commitment"),
    ("promise korchi, ar deri hobe na", "commitment"),
    ("ami nije giye chithi ta pathabo", "commitment"),
    ("sondhay ami dokane asbo nischoi", "commitment"),
    ("i'll finish the design by tonight", "commitment"),
    ("বন্ধুকে টাকা পাঠিয়ে দিব আজকেই", "commitment"),
    ("ami bajar theke mach kine anbo", "commitment"),
    ("will pay the full amount next week", "commitment"),
    ("ami kalke office e report joma dibo", "commitment"),
    ("obossoi dibo taka ta shukrobare", "commitment"),
    ("আমি আগামীকাল আসব তোমার বাসায়", "commitment"),
    ("ami phone kore janiye dibo sob", "commitment"),
    ("i promise to return the book soon", "commitment"),
    ("ami ekhoni bkash e pathiye dibo", "commitment"),
    ("ferot dibo tomar taka tin diner moddhe", "commitment"),
    ("আমি কাজটা করে দিব সন্ধ্যায়", "commitment"),
    ("ami nije dayitto niye korbo eta", "commitment"),
    # order
    ("dui kg chal ar ek kg dal pathao", "order"),
    ("ekta boro pizza order dao ekhoni", "order"),
    ("bashay 5 litre tel lagbe", "order"),
    ("order koro duita burger ar fries", "order"),
    ("তিন কেজি আলু পাঠিয়ে দাও", "order"),
    ("home delivery dao ei osudh gulo", "order"),
    ("ek dozen dim ano dokan theke", "order"),
    ("book koro charjoner ekta table", "order"),
    ("please send two shirts to my address", "order"),
    ("500 gram cha pata lagbe", "order"),
    ("অর্ডার দাও একটা কেক জন্মদিনের জন্য", "order"),
    ("reserve koro hall ta shukrobarer jonno", "order"),
    ("tin ta notebook pathao amar bashay", "order"),
    ("delivery dao boi gulo agamikal", "order"),
    ("ek kg murgi lagbe dupurer jonno", "order"),
    ("আনো দুই লিটার দুধ বাজার থেকে", "order"),
    ("order dao ekta taxi bimanbondorer jonno", "order"),
    ("2 piece charger pathiye dao", "order"),
    ("shobji gulo bashay pathao bikal bela", "order"),
    ("ekta notun phone order koro amar jonno", "order"),
    # query
    ("ei shirt tar dam koto porbe", "query"),
    ("train ta kobe chharbe station theke", "query"),
    ("kothay pabo bhalo maner chal", "query"),
    ("how much does the delivery charge cost", "query"),
    ("কবে আসবে তুমি ঢাকায়", "query"),
    ("jante chai, office kothay tomar", "query"),
    ("when does the shop close at night", "query"),
    ("keno deri holo ajke ashte", "query"),
    ("কত টাকা লাগবে মেরামত করতে", "query"),
    ("kivabe jabo mirpur theke uttara", "query"),
    ("what time is the meeting tomorrow", "query"),
    ("dokane ki notun boi ache", "query"),
    ("bolte parben, bank khola ache ki", "query"),
    ("কোনটা ভালো হবে আমার জন্য", "query"),
    ("which bus goes to the airport", "query"),
    ("hisab ta kobe pabo ami", "query"),
    ("where is the nearest pharmacy here", "query"),
    ("taka ta ki peyechi tumi", "query"),
    ("কীভাবে করব এই কাজটা", "query"),
    ("delivery pete koto din lagbe", "query"),
]

# (text, expected labels in clause order)
COMPOUND_CASES = [
    ("ami kalke taka dibo ar tumi mone koriye dio",
     ["commitment", "reminder"]),
    ("2kg chal pathao ar dam koto janiye dio", ["order", "reminder"]),
    ("report ta shesh korte hobe tarpor pathiye dibo",
     ["task", "commitment"]),
    ("bazar theke mach ano ebong ranna korte hobe", ["order", "task"]),
    ("dam koto ar delivery kobe pabo", ["query", "query"]),
    ("ami asbo kintu ektu deri hobe", ["commitment", "task"]),
    ("ekta pizza order dao, dam koto porbe?", ["order", "query"]),
    ("sokale alarm dao ar dupure mone koriye dio",
     ["reminder", "reminder"]),
    ("bank e jete hobe othoba online e korte hobe", ["task", "task"]),
    ("taka pathiye dibo ebong phone kore janabo",
     ["commitment", "commitment"]),
    ("osudh kinte hobe ar ma ke khawate mone koriye dio",
     ["task", "reminder"]),
    ("কাজটা করতে হবে আর টাকা পাঠিয়ে দিব", ["task", "commitment"]),
    ("chal lagbe 5kg ar dal lagbe 2kg", ["order", "order"]),
    ("kobe asbe tumi ar kothay dekha hobe", ["query", "query"]),
    ("ami kinbo boi ta tarpor tomake dibo",
     ["commitment", "commitment"]),
    ("meeting ache ki kalke? mone koriye dio sokale",
     ["query", "reminder"]),
    ("form joma dite hobe kintu age photo tulte hobe", ["task", "task"]),
    ("order dao ekta cake ar mone koriye dio sondhay",
     ["order", "reminder"]),
    ("i will pay tomorrow and remind me in the morning",
     ["commitment", "reminder"]),
    ("need to buy medicine and call the doctor", ["task", "task"]),
    ("tumi ki asbe othoba ami jabo", ["query", "commitment"]),
    ("bill dite hobe ajke; tarpor receipt rakhte hobe", ["task", "task"]),
    ("dokane jete hobe ar hisab check korte hobe", ["task", "task"]),
    ("ami pathabo taka ar tumi peye janiye dio",
     ["commitment", "reminder"]),
]

# (text, expected actor, expected flow)
DIRECTION_CASES = [
    ("ami Rahim ke 1000 taka pathabo", "self", "self_to_other"),
    ("dokandar ke bolo 3kg chal pathate", "other", "other_to_self"),
    ("tumi amake boi ta dao", "other", "other_to_self"),
    ("ami tomar taka ferot dibo kalke", "self", "self_to_other"),
    ("2 litre dudh pathao bashay", "other", "other_to_self"),
    ("ami dokan theke shirt kinbo", "self", "other_to_self"),
    ("customer ke bill pathiye dibo", "self", "self_to_other"),
    ("apni ekta table book koro", "other", "other_to_self"),
    ("ami agamikal office e jabo", "self", "self"),
    ("report ta likhte hobe rate", "self", "self"),
    ("ma ke phone korte mone koriye dio", "other", "other_to_self"),
    ("ami bkash e taka pathabo bondhu ke", "self", "self_to_other"),
    ("ekta taxi order dao amar jonno", "other", "other_to_self"),
    ("ami nije kaj ta kore dibo", "self", "self_to_other"),
    ("tumi hisab ta dekhao amake", "other", "other_to_self"),
    ("ami bazar theke sobji anbo", "self", "other_to_self"),
    ("shikkhok ke khata joma dibo", "self", "self_to_other"),
    ("500 gram misti pathiye dao", "other", "other_to_self"),
    ("ami kalke grame jabo", "self", "self"),
    ("bhai ke chithi pathabo agamikal", "self", "self_to_other"),
]


def run_eval():
    report = {}
    per_label = {}
    correct = 0
    for text, label in SINGLE_CASES:
        got = classify_clause(text, REF)
        ok = got["label"] == label and got["status"] == "resolved"
        correct += ok
        bucket = per_label.setdefault(label, [0, 0])
        bucket[0] += ok
        bucket[1] += 1
    report["single"] = {"correct": correct, "total": len(SINGLE_CASES),
                        "accuracy": correct / len(SINGLE_CASES),
                        "per_label": {k: f"{v[0]}/{v[1]}"
                                      for k, v in sorted(per_label.items())}}
    correct = split_ok = 0
    for text, labels in COMPOUND_CASES:
        got = analyze_agentic(text, REF)
        split_ok += len(got["clauses"]) == len(labels)
        correct += got["labels"] == labels
    report["compound"] = {
        "correct": correct, "total": len(COMPOUND_CASES),
        "accuracy": correct / len(COMPOUND_CASES),
        "split_count_correct": split_ok}
    correct = 0
    for text, actor, flow in DIRECTION_CASES:
        d = classify_clause(text, REF)["direction"]
        correct += d["actor"] == actor and d["flow"] == flow
    report["direction"] = {"correct": correct,
                           "total": len(DIRECTION_CASES),
                           "accuracy": correct / len(DIRECTION_CASES)}
    return report


if __name__ == "__main__":
    start = time.perf_counter()
    report = run_eval()
    elapsed = time.perf_counter() - start
    for name, row in report.items():
        print(f"{name:10s} {row['correct']}/{row['total']} "
              f"= {row['accuracy']:.3f}  {row}")
    print(f"probe wall time {elapsed * 1000:.0f} ms for "
          f"{len(SINGLE_CASES) + len(COMPOUND_CASES) + len(DIRECTION_CASES)}"
          " cases (this VM, not a phone number)")
