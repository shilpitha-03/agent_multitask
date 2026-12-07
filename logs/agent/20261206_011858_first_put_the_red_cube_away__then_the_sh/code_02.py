look("home_look")
p = pick("red cube")
print(p)
if p == "picked":
    q = place_in(destination_for("red cube"))
    print(q)
    if q == "placed":
        print(verify_in("brown cup", "red cube"))
