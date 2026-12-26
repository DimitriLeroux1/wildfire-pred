
import geopandas as gpd
import matplotlib.pyplot as plt

gdf = gpd.read_file(
    "data/gofer/GOFER_Combined/GOFERC_fireProg.shp"
)

print(gdf.head())
print(gdf.columns)
print(gdf.crs)
print(gdf["fname"].unique())
print(gdf.shape)

fire = gdf[
    gdf["fname"] == gdf["fname"].iloc[0]
].sort_values("timestep")

fire.plot(
    column="timestep",
    cmap="YlOrRd",
    legend=True
)

plt.title("Historical wildfire progression")
plt.show()
