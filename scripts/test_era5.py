import ee

ee.Initialize(project="modular-decoder-422209-h6")

dataset = ee.ImageCollection(
    "ECMWF/ERA5_LAND/HOURLY"
)

image = dataset.filterDate(
    "2020-08-15T14:00:00",
    "2020-08-15T15:00:00"
).first()

print("Connexion réussie !")
print(image.bandNames().getInfo())