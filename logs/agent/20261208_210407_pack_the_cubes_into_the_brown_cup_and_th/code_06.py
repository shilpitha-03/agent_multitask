look("home_look")
r = pick("pencil sharpener")
print(r)
if r == "picked":
    p = place_in(destination_for("pencil sharpener"))
    print(p)
