r = pick("pencil sharpener")
print(r)
if r == "picked":
    p = place_in("red cup")
    print(p)
    if p == "placed":
        print(verify_in("red cup", "pencil sharpener"))
