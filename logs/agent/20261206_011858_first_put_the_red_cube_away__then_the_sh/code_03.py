look("home_look")
p = pick("pencil sharpener")
print(p)
if p == "picked":
    q = place_in(destination_for("pencil sharpener"))
    print(q)
    if q == "placed":
        print(verify_in("red cup", "pencil sharpener"))
