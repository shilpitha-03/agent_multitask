look("home_look")
r = pick("red cube")
print(r)
if r == "picked":
    p = place_in(destination_for("red cube"))
    print(p)
