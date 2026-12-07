for p in ["verify_red_cup", "home_look"]:
    try:
        print(look(p))
        break
    except Exception as e:
        print("err", p, e)
