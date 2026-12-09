look("home_look")
r = pick("yellow cube")
print(r)
if r == "picked":
    p = place_in(destination_for("yellow cube"))
    print(p)
