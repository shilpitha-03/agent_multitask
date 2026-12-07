r = search("yellow cube")
print(r)
if r["found"] and r["check"]["ok"]:
    p = pick("yellow cube")
    print(p)
    if p == "picked":
        print(place_in(destination_for("yellow cube")))
        print(verify_in("brown cup", "yellow cube"))
