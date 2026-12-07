look("home_look")
p = pick("yellow cube")
print(p)
if p == "picked":
    q = place_in(destination_for("yellow cube"))
    print(q)
    if q == "placed":
        print(verify_in("brown cup", "yellow cube"))
