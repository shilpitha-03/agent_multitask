s = search("yellow cube")
print(s)
if s.get("found") and s["check"]["ok"]:
    r = pick("yellow cube")
    print(r)
    if r == "picked":
        p = place_in("brown cup")
        print(p)
        if p == "placed":
            print(verify_in("brown cup", "yellow cube"))
