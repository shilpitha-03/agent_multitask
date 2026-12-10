r = search("pencil sharpener", poses=["search_right", "scene"])
print(r)
if r.get("found") and r["check"]["ok"]:
    p = pick("pencil sharpener")
    print(p)
    if p == "picked":
        q = place_in("red cup")
        print(q)
        if q == "placed":
            print(verify_in("red cup", "pencil sharpener"))
