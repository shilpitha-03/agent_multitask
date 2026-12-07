look("home_look")
r = pick("yellow cube")
print(r)
if r == "picked":
    print(place_in(destination_for("yellow cube")))
