
import requests
import time
import threading

from agent.state import FarmerState


GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

# Cache configuration
GEOCODE_TTL = 24 * 60 * 60
WEATHER_TTL = 30 * 60
STALE_FALLBACK_TTL = 6 * 60 * 60

# Retry configuration
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2

_cache = {}
_cache_lock = threading.Lock()


# ============================================================
# CACHE HELPERS
# ============================================================

def get_cached(key, ttl):
    """Return cached data if it is still fresh."""

    with _cache_lock:
        entry = _cache.get(key)

        if not entry:
            return None

        age = time.monotonic() - entry["timestamp"]

        if age <= ttl:
            return entry["data"]

        return None


def get_stale_cached(key, max_age):
    """Return older cached data for fallback after API failure."""

    with _cache_lock:
        entry = _cache.get(key)

        if not entry:
            return None

        age = time.monotonic() - entry["timestamp"]

        if age <= max_age:
            return entry["data"]

        return None


def set_cached(key, data):
    """Store data in memory cache."""

    with _cache_lock:
        _cache[key] = {
            "timestamp": time.monotonic(),
            "data": data
        }


# ============================================================
# GEOCODING
# ============================================================

def get_coordinates(location):
    """Get coordinates using cached geocoding results."""

    cache_key = f"coordinates:{location.strip().lower()}"

    cached = get_cached(cache_key, GEOCODE_TTL)

    if cached is not None:
        print("GEOCODING CACHE HIT")
        return cached

    print("GEOCODING API REQUEST")

    params = {
        "name": location,
        "count": 1,
        "language": "en",
        "format": "json",
        "countryCode": "IN"
    }

    response = requests.get(
        GEOCODING_URL,
        params=params,
        timeout=10
    )

    response.raise_for_status()

    data = response.json()
    results = data.get("results", [])

    if not results:
        return None

    result = results[0]

    coordinates = {
        "latitude": result["latitude"],
        "longitude": result["longitude"],
        "name": result["name"],
        "admin1": result.get("admin1"),
        "country": result.get("country")
    }

    set_cached(cache_key, coordinates)

    return coordinates


# ============================================================
# WEATHER FORECAST WITH RETRY AND CACHE FALLBACK
# ============================================================

def get_weather_forecast(latitude, longitude):
    """
    Fetch today's and tomorrow's weather.

    Features:
    - Fresh cache
    - Limited API retries
    - Exponential backoff
    - Stale cache fallback
    """

    cache_key = f"weather:{latitude:.4f}:{longitude:.4f}"

    cached = get_cached(cache_key, WEATHER_TTL)

    if cached is not None:
        print("WEATHER CACHE HIT")
        return cached, False

    print("WEATHER API REQUEST")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "precipitation_probability_max"
        ],
        "timezone": "Asia/Kolkata",
        "forecast_days": 2
    }

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            print(
                f"WEATHER API ATTEMPT: "
                f"{attempt}/{MAX_RETRIES}"
            )

            response = requests.get(
                WEATHER_URL,
                params=params,
                timeout=10
            )

            response.raise_for_status()

            data = response.json()
            daily = data["daily"]

            if len(daily["time"]) < 2:
                raise ValueError(
                    "Incomplete weather forecast received."
                )

            # Today's weather
            today = {
                "date": daily["time"][0],
                "max_temperature": daily["temperature_2m_max"][0],
                "min_temperature": daily["temperature_2m_min"][0],
                "precipitation": daily["precipitation_sum"][0],
                "rain_probability": daily["precipitation_probability_max"][0]
            }

            # Tomorrow's weather
            tomorrow = {
                "date": daily["time"][1],
                "max_temperature": daily["temperature_2m_max"][1],
                "min_temperature": daily["temperature_2m_min"][1],
                "precipitation": daily["precipitation_sum"][1],
                "rain_probability": daily["precipitation_probability_max"][1]
            }

            forecast = {
                "today": today,
                "tomorrow": tomorrow,

                # Backward compatibility
                **tomorrow
            }

            # Save successful forecast
            set_cached(cache_key, forecast)

            print("TODAY WEATHER:", today)
            print("TOMORROW WEATHER:", tomorrow)

            return forecast, False

        except requests.exceptions.HTTPError as error:

            status_code = (
                error.response.status_code
                if error.response is not None
                else None
            )

            print("WEATHER HTTP ERROR:", error)

            # Retry only temporary HTTP errors
            retryable = (
                status_code == 429 or
                status_code in (500, 502, 503, 504)
            )

            if not retryable:
                break

        except requests.exceptions.RequestException as error:

            print("WEATHER REQUEST ERROR:", error)

        except ValueError as error:

            print("WEATHER DATA ERROR:", error)
            break

        # Exponential backoff
        if attempt < MAX_RETRIES:

            wait_seconds = RETRY_BASE_DELAY ** attempt

            print(
                f"Retrying weather API in "
                f"{wait_seconds} seconds..."
            )

            time.sleep(wait_seconds)

    # ========================================================
    # STALE CACHE FALLBACK
    # ========================================================

    stale_data = get_stale_cached(
        cache_key,
        STALE_FALLBACK_TTL
    )

    if stale_data is not None:

        print("USING STALE WEATHER CACHE")

        return stale_data, True

    raise RuntimeError(
        "Weather service is temporarily unavailable. "
        "No cached forecast is available."
    )


# ============================================================
# WEATHER NODE
# ============================================================

def weather_node(state: FarmerState):

    location = state.get("location")

    # Location validation
    if not location:

        return {
            "weather_context": "",
            "weather_data": {},
            "weather_error": (
                "Location is required for weather information."
            )
        }

    try:

        # STEP 1: Get coordinates
        coordinates = get_coordinates(location)

        if coordinates is None:

            print("LOCATION NOT FOUND:", location)

            return {
                "weather_context": "",
                "weather_data": {},
                "weather_error": (
                    f"Location '{location}' not found."
                )
            }

        latitude = coordinates["latitude"]
        longitude = coordinates["longitude"]

        print("Latitude:", latitude)
        print("Longitude:", longitude)

        # STEP 2: Get forecast
        forecast, is_stale = get_weather_forecast(
            latitude,
            longitude
        )

        today = forecast["today"]
        tomorrow = forecast["tomorrow"]

        print("TODAY WEATHER:", today)
        print("TOMORROW WEATHER:", tomorrow)

        # STEP 3: Build weather context
        weather_context = f"""
LOCATION: {coordinates["name"]}, {coordinates.get("admin1") or ""}

TODAY'S WEATHER:

Date: {today["date"]}

Maximum Temperature:
{today["max_temperature"]} °C

Minimum Temperature:
{today["min_temperature"]} °C

Expected Precipitation:
{today["precipitation"]} mm

Rain Probability:
{today["rain_probability"]} %

TOMORROW'S WEATHER:

Date: {tomorrow["date"]}

Maximum Temperature:
{tomorrow["max_temperature"]} °C

Minimum Temperature:
{tomorrow["min_temperature"]} °C

Expected Precipitation:
{tomorrow["precipitation"]} mm

Rain Probability:
{tomorrow["rain_probability"]} %

Data source: Open-Meteo.

Cached fallback used: {is_stale}

IMPORTANT:
- Clearly distinguish today's forecast from tomorrow's forecast.
- Do not invent weather values.
- If cached fallback is used, inform the user that the forecast may be older.
"""

        return {
            "latitude": latitude,
            "longitude": longitude,
            "weather_context": weather_context,
            "weather_data": forecast,
            "weather_error": None
        }

    except Exception as error:

        print("WEATHER ERROR:", error)

        return {
            "weather_context": "",
            "weather_data": {},
            "weather_error": str(error)
        }
