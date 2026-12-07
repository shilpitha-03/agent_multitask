for p in ["search_right", "search_left", "rest"]:
    try:
        print(look(p))
        break
    except Exception as e:
        print("err", p, e)
