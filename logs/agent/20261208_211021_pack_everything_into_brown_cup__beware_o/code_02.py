look("home_look")
res = pick("red cube", into="brown cup")
print(res)
if res == "picked":
    print(place_in("brown cup"))
