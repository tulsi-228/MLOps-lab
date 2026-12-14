from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017/")

try:
    client.admin.command("ping")
    print("MongoDB connection successful!")

    db = client["HeatShield"]
    collection = db["heat_predictions"]

    print("Database:", db.name)
    print("Collection:", collection.name)

except Exception as e:
    print("MongoDB connection failed:")
    print(e)

finally:
    client.close()