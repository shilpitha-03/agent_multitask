p = pick("yellow cube")
print(p)
if p == "picked":
    pl = place_in(destination_for("yellow cube"))
    print(pl)
    if pl == "placed":
        print(verify_in("brown cup", "yellow cube"))
