"""Verified Paws (working title) - demo app.

Run:  streamlit run app.py
Put pet photos in the folder  library/  first (see README.md).
"""
import glob
import io
import os

import streamlit as st
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

import checker
from checker import Library, flip
import need
import petcheck

HERE = os.path.dirname(os.path.abspath(__file__))
LIBRARY_DIR = os.path.join(HERE, "library")
SAMPLES_DIR = os.path.join(HERE, "samples")
MAX_CHECKS = 15              # per visitor session: simple abuse limit (upload size limit: .streamlit/config.toml)

st.set_page_config(page_title="Verified Paws", page_icon="🐾", layout="centered")


def open_photo(source):
    """Open a photo the right way up. Phone cameras store the rotation as a note inside the file."""
    return ImageOps.exif_transpose(Image.open(source)).convert("RGB")


# ---------- data that lives for the whole server ----------
@st.cache_resource(show_spinner="Building the photo library (first start only)...")
def base_library():
    lib = Library()
    for p in sorted(glob.glob(os.path.join(LIBRARY_DIR, "*")))[:300]:
        try:
            lib.add(open_photo(p), os.path.basename(p), owner="existing appeal")
        except (UnidentifiedImageError, OSError):
            pass
    return lib, example_appeals(lib)


# Made-up rescuers and pets, so the Donate tab is not empty on a first visit.
EXAMPLES = [
    ("Mochi", "Seri Paws Shelter (example)", 4, 0.40),
    ("Bintang", "Aunty Lim (example rescuer)", 24, 0.15),
    ("Oyen", "Klang Strays Project (example)", 10, 0.70),
    ("Lucky", "Farid (example rescuer)", 60, 0.0),
]


def example_appeals(lib):
    """Turn the first few library photos into ready-made example appeals."""
    out = []
    n = len(lib.items)
    spread = sorted({(2 * k + 1) * n // 8 for k in range(4)}) if n else []   # four photos spread across the library
    for item, (pet, rescuer, age, part) in zip([lib.items[i] for i in spread], EXAMPLES):
        is_cat = item["name"][:1].isupper()          # Oxford-IIIT file names: cats start with a capital
        details = dict(Type=2 if is_cat else 1, Age=age, Gender=1, MaturitySize=2, FurLength=1, Health=1,
                       Vaccinated=2, Dewormed=2, Sterilized=2, Breed1=307, Breed2=0, Quantity=1, Fee=0)
        days = need.expected_days(details)
        daily = need.DEFAULT_DAILY_COST
        goal = int(round(days * daily / 10.0)) * 10 if days is not None else 150
        item["owner"] = rescuer                      # the photo now belongs to this example rescuer
        item["name"] = f"{pet} (appeal by {rescuer})"
        out.append({"pet": pet, "rescuer": rescuer, "story": f"Food and care until {pet} finds a home.",
                    "goal": goal, "raised": int(goal * part), "img": item["img"], "status": "verified",
                    "example": True, "id": f"ex{len(out)}",
                    "plan": {"days": days, "daily": daily, "quantity": 1, "in_line": days is not None}})
    return out


# ---------- data that lives for one visitor ----------
if "lib" not in st.session_state:
    base, examples = base_library()
    lib = Library()
    lib.items = list(base.items)          # visitor gets a private copy to add to
    st.session_state.lib = lib
    st.session_state.appeals = [dict(e) for e in examples]    # example appeals + what this visitor publishes
    st.session_state.sample_imgs = [e["img"] for e in examples] or [it["img"] for it in lib.items[:2]]
    st.session_state.checks = 0
    st.session_state.result = None
lib = st.session_state.lib


# ---------- helpers ----------
def make_stolen(img):
    """Demo cheater: heavy crop + caption."""
    w, h = img.size
    out = img.crop((int(w * .2), int(h * .2), int(w * .8), int(h * .8)))
    d = ImageDraw.Draw(out)
    d.rectangle([0, int(out.height * .85), out.width, out.height], fill="white")
    d.text((10, int(out.height * .88)), "PLEASE HELP - URGENT", fill="black")
    return out


def run_check(img, rescuer, pet, story, goal):
    if st.session_state.checks >= MAX_CHECKS:
        st.session_state.result = {"error": "Check limit reached for this visit. Please come back later."}
        return
    st.session_state.checks += 1
    tier, score = petcheck.pet_tier(img)
    if tier == "none":
        st.session_state.result = {"not_pet": True, "img": img.convert("RGB"), "pet_score": score}
        return
    res = lib.check(img, owner=rescuer)
    res["pet_score"] = score
    if tier == "unsure" and res["verdict"] == "clear":
        res["verdict"] = "unsure_pet"
    res.update(img=img.convert("RGB"), rescuer=rescuer, pet=pet, story=story, goal=goal)
    st.session_state.result = res


def publish(res, status):
    st.session_state.appeals.insert(0, {
        "pet": res["pet"], "rescuer": res["rescuer"], "story": res["story"],
        "goal": res["goal"], "raised": 0, "img": res["img"], "status": status,
        "plan": dict(st.session_state.plan), "id": f"new{len(st.session_state.appeals)}"})
    lib.add(res["img"], name=f'{res["pet"]} (appeal by {res["rescuer"]})', owner=res["rescuer"])
    st.session_state.result = None


# ---------- page ----------
st.title("🐾 Verified Paws")
if not petcheck.available():
    st.error("The file pet_model.onnx is missing. Export it from Kaggle (see README.md) and put it next to app.py.")
    st.stop()
st.caption("Demo. All appeals are examples and all payments are simulated. Nothing is charged.")

tab_new, tab_give, tab_how = st.tabs(["Start an appeal", "Donate", "How it works"])

with tab_new:
    st.subheader("1. Tell us about the pet")
    c1, c2 = st.columns(2)
    rescuer = c1.text_input("Your name or shelter", "Aina (rescuer)", max_chars=40)
    pet = c2.text_input("Pet's name", "Milo", max_chars=30)
    story = st.text_area("What is the money for?", "Food and care until Milo finds a home.", max_chars=400)

    YNU = {"Yes": 1, "No": 2, "Not sure": 3}
    d1, d2, d3 = st.columns(3)
    kind = d1.selectbox("Dog or cat", ["Dog", "Cat"])
    age = d2.number_input("Age (months)", min_value=0, max_value=255, value=6)
    gender = d3.selectbox("Gender", ["Male", "Female", "Mixed group"])
    d4, d5, d6 = st.columns(3)
    size = d4.selectbox("Adult size", ["Small", "Medium", "Large"], index=1)
    fur = d5.selectbox("Fur", ["Short", "Medium", "Long"])
    health = d6.selectbox("Health", ["Healthy", "Minor injury", "Serious injury"])
    d7, d8, d9 = st.columns(3)
    vacc = d7.selectbox("Vaccinated", list(YNU), index=1)
    deworm = d8.selectbox("Dewormed", list(YNU), index=1)
    neuter = d9.selectbox("Neutered", list(YNU), index=1)
    d10, d11, d12 = st.columns(3)
    quantity = d10.number_input("How many pets in this appeal", min_value=1, max_value=20, value=1)
    mixed = d11.checkbox("Mixed breed", value=True)
    fee = d12.checkbox("Adoption fee will be charged", value=False)

    details = dict(Type=1 if kind == "Dog" else 2, Age=age,
                   Gender=["Male", "Female", "Mixed group"].index(gender) + 1,
                   MaturitySize=["Small", "Medium", "Large"].index(size) + 1,
                   FurLength=["Short", "Medium", "Long"].index(fur) + 1,
                   Health=["Healthy", "Minor injury", "Serious injury"].index(health) + 1,
                   Vaccinated=YNU[vacc], Dewormed=YNU[deworm], Sterilized=YNU[neuter],
                   Breed1=307 if mixed else 0, Breed2=0, Quantity=quantity, Fee=1 if fee else 0)
    days = need.expected_days(details)

    st.subheader("2. Set the goal")
    g1, g2 = st.columns(2)
    daily = g1.number_input("Daily care cost per pet (RM)", min_value=1, max_value=100,
                            value=need.DEFAULT_DAILY_COST,
                            help="Food and litter. RM 5 a day is a starting guess; use your real cost.")
    extra = g2.number_input("One-off vet costs (RM)", min_value=0, max_value=5000, value=0, step=10,
                            help="Vaccination, neutering, treatment. Enter what your vet quoted.")
    suggested = None
    if days is not None:
        suggested = int(round((days * daily * quantity + extra) / 10.0)) * 10
        st.info(f"Pets like this are typically in care for about **{days:.0f} days**. "
                f"At RM {daily} a day that is a suggested goal of **RM {suggested}**. "
                "This is a typical value for similar pets, not a promise for this one.")
    goal = st.number_input("Amount needed (RM)", min_value=10, max_value=20000,
                           value=min(max(suggested, 10), 20000) if suggested is not None else 150, step=10)
    in_line = suggested is not None and goal <= 2 * max(suggested, 10)
    if suggested is not None and not in_line:
        st.warning("This is more than double the typical amount for similar pets. "
                   "That can be fine; please explain the extra cost in your story so donors understand.")
    st.session_state.plan = {"days": days, "daily": daily, "quantity": quantity, "in_line": in_line}

    st.subheader("3. Add a photo")
    up = st.file_uploader("Photo of the pet", type=["jpg", "jpeg", "png"])
    if up is not None and st.button("Check this photo", type="primary"):
        try:
            run_check(open_photo(io.BytesIO(up.getvalue())), rescuer, pet, story, goal)
        except (UnidentifiedImageError, OSError):
            st.session_state.result = {"error": "That file could not be read as a photo."}

    st.write("No photo handy? Try one of these:")
    b1, b2, b3 = st.columns(3)
    samples = sorted(glob.glob(os.path.join(SAMPLES_DIR, "*")))
    if b1.button("Honest new photo", disabled=not samples, key="s_clean",
                 help=None if samples else "Put one photo in samples/ to enable"):
        run_check(open_photo(samples[0]), rescuer, pet, story, goal)
    if b2.button("Stolen: cropped + caption", disabled=not lib.items, key="s_crop"):
        run_check(make_stolen(st.session_state.sample_imgs[0]), rescuer, pet, story, goal)
    if b3.button("Stolen: mirrored", disabled=not lib.items, key="s_flip"):
        run_check(flip(st.session_state.sample_imgs[-1 if len(st.session_state.sample_imgs) < 2 else 1]), rescuer, pet, story, goal)

    res = st.session_state.result
    if res:
        st.subheader("4. Result")
        if "error" in res:
            st.warning(res["error"])
        elif res.get("not_pet"):
            st.warning("We could not see a cat or a dog in this photo. Please use a clear photo of the pet.")
            st.image(res["img"], width=260)
            st.caption(f'Pet score {res["pet_score"]:.2f} (needs to be above {petcheck.PET_MIN:.2f}).')
        elif res["verdict"] == "unsure_pet":
            st.warning("We are not sure this photo shows a cat or a dog. Try a clearer, closer photo, "
                       "or publish without a badge and a person will take a look.")
            st.image(res["img"], width=260)
            st.caption(f'Pet score {res["pet_score"]:.2f} (badge needs above {petcheck.PET_THRESHOLD:.2f}). '
                       'No matching photo was found.')
            if st.button("Publish without badge (sent for review)", key="pub_unsure"):
                publish(res, "review")
                st.rerun()
        elif res["verdict"] == "clear":
            st.success("Clear. We see a pet, and this photo does not match any photo from another appeal.")
            st.image(res["img"], width=260)
            if st.button("Publish with Original photo badge", type="primary", key="pub_ok"):
                publish(res, "verified")
                st.rerun()
        else:
            if res["verdict"] == "copy":
                st.error("Likely copy. This photo matches a photo already used in another appeal.")
            else:
                st.warning("Similar scene. This looks like the same place as a photo in another appeal.")
            a, b = st.columns(2)
            a.image(res["img"], caption="Your photo", width="stretch")
            b.image(res["match"]["img"], caption=f'Already on file: {res["match"]["name"]}',
                    width="stretch")
            st.caption(f'Evidence: {res["inliers"]} matching spots (copy above {checker.T_COPY}), '
                       f'fingerprint distance {res["phash_dist"]} (copy at {checker.T_PHASH} or less).')
            if res["verdict"] == "similar" and st.button("Publish without badge (sent for review)", key="pub_rev"):
                publish(res, "review")
                st.rerun()
            if res["verdict"] == "copy":
                st.info("This appeal cannot be published. If this is your own photo, contact the team with proof.")

with tab_give:
    appeals = st.session_state.appeals
    if not appeals:
        st.info("No appeals yet. Publish one in the first tab and it will appear here.")
    for i, ap in enumerate(appeals):
        with st.container(border=True):
            left, right = st.columns([1, 2])
            left.image(ap["img"], width="stretch")
            badge = "✅ Original photo" if ap["status"] == "verified" else "🕒 Under review"
            right.markdown(f'**{ap["pet"]}** · {ap["rescuer"]} · {badge}')
            if ap.get("example"):
                right.caption("Example appeal for the demo. Not a real pet or rescuer.")
            right.write(ap["story"])
            right.progress(min(ap["raised"] / ap["goal"], 1.0),
                           text=f'RM {ap["raised"]} of RM {ap["goal"]}')
            plan = ap["plan"]
            unit = plan["daily"] * plan["quantity"]
            if plan["days"] is not None:
                note = f'Goal based on about {plan["days"]:.0f} days of care at RM {plan["daily"]} a day.'
                if plan["in_line"]:
                    note += " In line with similar pets."
                right.caption(note)
            choices = {f"1 day of care · RM {unit}": unit, f"1 week · RM {unit * 7}": unit * 7,
                       f"1 month · RM {unit * 30}": unit * 30}
            pick = right.radio("Give", list(choices), horizontal=True, key=f"amt_{ap['id']}")
            amount = choices[pick]
            if right.button("Pay (simulated)", key=f"pay_{ap['id']}"):
                ap["raised"] += amount
                st.toast(f"Simulated payment of RM {amount} recorded. Nothing was charged.")
                st.rerun()

with tab_how:
    st.markdown(f"""
**What the check does**

0. A *pet check* looks for a cat or a dog. If it is unsure, the appeal can still be published, without a badge, for a person to review.
1. A *fingerprint* test catches photos that were re-saved, shrunk or blurred.
2. A *matching spots* test catches photos that were cropped, mirrored or had a caption added.
3. Your photo is only compared with photos from **other** people's appeals.

**How the suggested goal works**

A model trained on 14,993 past PetFinder.my adoption profiles estimates how long pets with similar details
typically wait for a home. Days in care times your daily cost gives the suggested goal. You can always change it.

**What the verdicts mean**

- **Clear**: no match. The appeal gets an Original photo badge. The badge is about the photo only; it does not prove the story.
- **Similar scene**: same place as another appeal's photo. A person takes a look.
- **Likely copy**: the photo is already in use elsewhere. The appeal is not published.

Photos on file right now: **{len(lib.items)}**. Checks used this visit: **{st.session_state.checks} of {MAX_CHECKS}**.
""")
