p = pick("red cube")
print(p)
if p == "picked":
    pl = place_in(destination_for("red cube"))
    print(pl)
    if pl == "placed":
        print(verify_in("brown cup", "red cube"))
