from nexus.model_config import load_model_settings


def test_model_settings_load_from_config():
    settings = load_model_settings()

    assert settings.time_model.walk_kmph == 5.0
    assert settings.time_model.road_kmph == {
        "auto": 25.0,
        "bike_taxi": 30.0,
        "cab": 28.0,
    }
    assert settings.time_model.pickup_min == {
        "auto": 4.0,
        "bike_taxi": 3.0,
        "cab": 5.0,
    }
    assert settings.time_model.traffic_a == 0.5
    assert settings.time_model.wait_fraction == 0.5
    assert set(settings.app_fare_multipliers) == {
        "auto_app",
        "bike_taxi",
        "cab",
    }
    assert settings.app_fare_multipliers["auto_app"].low == 1.0
    assert settings.app_fare_multipliers["auto_app"].high == 1.0
    assert set(settings.planning_surge) == {"bike_taxi", "cab"}
    assert settings.service_unavailability_probability == 0.05
    assert settings.service_decline_probability == 0.03
    assert settings.rollouts_per_plan == 100
    assert settings.reliability_top_k == 3
    assert settings.on_time_confidence == 0.90
    assert settings.execution_noise_sigma == 0.20
