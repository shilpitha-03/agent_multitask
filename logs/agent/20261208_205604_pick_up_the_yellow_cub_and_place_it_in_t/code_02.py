look("home_look")
r = pick("yellow cube", into="red cup")
print(r)
if r == "picked":
    p = place_in("red cup")
    print(p)
