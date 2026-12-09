look("home_look")
r = pick("yellow cube")
print(r)
if r == "picked":
    p = place_in(destination_for("yellow cube"))
    print(p)
    if p == "placed":
        print(verify_in("brown cup", "yellow cube"))
