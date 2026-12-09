print(is_holding())
if is_holding():
    r = place_in("brown cup")
    print(r)
    if r == "placed":
        print(verify_in("brown cup", "yellow cube"))
