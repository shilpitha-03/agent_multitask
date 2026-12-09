look("home_look")
r = locate("pencil sharpener")
print(r)
if not (r["found"] and r["check"]["ok"]):
    r = search("pencil sharpener")
    print(r)
