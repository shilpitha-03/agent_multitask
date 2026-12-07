look("home_look")
p = pick("yellow cube")
print(p)
if p == "picked":
    print(place_in(destination_for("yellow cube")))
    print(verify_in("brown cup", "yellow cube"))
