from frankenstein2.llm.qwen import CompletionFilter


def run(deltas):
    f = CompletionFilter()
    return "".join(f.feed(d) for d in deltas) + f.flush()


def test_spaces_between_deltas_are_kept():
    assert run([" Tunayo", " sofa", " ya", " ngozi", " kwa", " euro", " 499."]) == "Tunayo sofa ya ngozi kwa euro 499."


def test_stops_at_the_next_question_even_split_across_deltas():
    assert run(["Bei ni euro 499.", "\nQues", "tion: what", " else"]) == "Bei ni euro 499."
    assert run(["Ndatenda.", " Text:", "ndakamuka"]) == "Ndatenda."


def test_think_tags_and_answer_marker_dropped():
    assert run(["<think>", "</think>", " Answer:", " Webale", " nnyo."]) == "Webale nnyo."


def test_nothing_after_the_stop():
    f = CompletionFilter()
    assert f.feed("Ok. Question:") == "Ok."
    assert f.feed(" more") == "" and f.flush() == ""
