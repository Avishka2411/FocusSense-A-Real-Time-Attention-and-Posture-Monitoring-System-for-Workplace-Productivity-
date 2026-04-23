#!/usr/bin/env python3
"""
Configuration Manager for FocusSense Attention Tracker
====================================================
Handles all configuration settings with work scenario optimization,
user preferences, and performance tuning capabilities.

Features:
- JSON-based configuration storage
- Work scenario presets (programming, reading, meetings, studying)
- Runtime configuration updates
- Validation and error handling
- User-friendly configuration summaries
"""

import json
import os
from datetime import datetime
from typing import Dict, Any, Optional

class ConfigManager:
    def __init__(self, config_file: str = "focussense_config.json"):
        self.config_file = config_file
        self.config = {}
        self.default_config = self._get_default_config()
        
        # Load existing config or create default
        self.load_config()
        
        # Ensure all required keys exist
        self._validate_and_update_config()
        
        # Save updated config
        self.save_config()
        
        print(f"✓ ConfigManager initialized: {config_file}")

    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration values"""
        return {
            "attention_thresholds": {
                "head_tilt_normal": 35,
                "head_tilt_extreme": 60,
                "reading_tolerance": 25,
                "brief_distraction_seconds": 3
            },
            "posture_analysis": {
                "slouch_threshold": 140,
                "baseline_deviation_threshold": 25,
                "calibration_frames": 30
            },
            "movement_analysis": {
                "typing_tolerance": 0.15,
                "movement_threshold": 0.12,
                "excessive_movement_threshold": 0.25,
                "fidgeting_threshold": 0.08
            },
            "scoring": {
                "typing_activity_bonus": 5,
                "reading_position_bonus": 3,
                "default_work_score": 75,
                "excellent_threshold": 70,
                "moderate_threshold": 50
            },
            "performance": {
                "gui_update_interval_ms": 500,
                "max_history_hours": 2,
                "data_retention_days": 30,
                "auto_optimization": True
            },
            "camera": {
                "device_id": 0,
                "width": 640,
                "height": 480,
                "fps": 30
            },
            "work_scenarios": {
                "programming": {
                    "typing_tolerance": 0.20,
                    "head_tilt_normal": 40,
                    "typing_activity_bonus": 8,
                    "movement_threshold": 0.15
                },
                "reading": {
                    "head_tilt_normal": 45,
                    "reading_tolerance": 35,
                    "reading_position_bonus": 5,
                    "movement_threshold": 0.08
                },
                "meetings": {
                    "head_tilt_normal": 25,
                    "movement_threshold": 0.06,
                    "excessive_movement_threshold": 0.15,
                    "brief_distraction_seconds": 2
                },
                "studying": {
                    "head_tilt_normal": 30,
                    "reading_tolerance": 30,
                    "brief_distraction_seconds": 4,
                    "movement_threshold": 0.10
                }
            },
            "metadata": {
                "created": datetime.now().isoformat(),
                "version": "1.0",
                "last_updated": datetime.now().isoformat(),
                "current_scenario": "default"
            }
        }

    def load_config(self):
        """Load configuration from file"""
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r') as f:
                    self.config = json.load(f)
                print(f"✓ Configuration loaded from {self.config_file}")
            else:
                print(f"⚠ Config file not found, using defaults")
                self.config = self.default_config.copy()
        except Exception as e:
            print(f"❌ Error loading config: {e}")
            print("Using default configuration")
            self.config = self.default_config.copy()

    def save_config(self):
        """Save current configuration to file"""
        try:
            # Update metadata
            if "metadata" in self.config:
                self.config["metadata"]["last_updated"] = datetime.now().isoformat()
            
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=2)
            print(f"✓ Configuration saved to {self.config_file}")
            return True
        except Exception as e:
            print(f"❌ Error saving config: {e}")
            return False

    def _validate_and_update_config(self):
        """Ensure config has all required keys with defaults"""
        def merge_dict(base: dict, overlay: dict) -> dict:
            """Recursively merge dictionaries, keeping existing values"""
            for key, value in overlay.items():
                if key not in base:
                    base[key] = value
                elif isinstance(value, dict) and isinstance(base[key], dict):
                    base[key] = merge_dict(base[key], value)
            return base
        
        # Merge with defaults to ensure all keys exist
        self.config = merge_dict(self.config, self.default_config)

    def get(self, section: str, key: str, default: Any = None) -> Any:
        """Get configuration value"""
        try:
            return self.config.get(section, {}).get(key, default)
        except Exception as e:
            print(f"❌ Error getting config {section}.{key}: {e}")
            return default

    def set(self, section: str, key: str, value: Any) -> bool:
        """Set configuration value"""
        try:
            if section not in self.config:
                self.config[section] = {}
            self.config[section][key] = value
            return True
        except Exception as e:
            print(f"❌ Error setting config {section}.{key}: {e}")
            return False

    def get_section(self, section: str) -> Dict[str, Any]:
        """Get entire configuration section"""
        return self.config.get(section, {})

    def update_section(self, section: str, values: Dict[str, Any]) -> bool:
        """Update multiple values in a section"""
        try:
            if section not in self.config:
                self.config[section] = {}
            self.config[section].update(values)
            return True
        except Exception as e:
            print(f"❌ Error updating section {section}: {e}")
            return False

    def update_for_work_scenario(self, scenario: str):
        """Update configuration for specific work scenario"""
        if scenario not in self.config.get("work_scenarios", {}):
            print(f"⚠ Unknown scenario: {scenario}")
            return False
        
        try:
            scenario_config = self.config["work_scenarios"][scenario]
            
            # Apply scenario-specific settings
            for key, value in scenario_config.items():
                if key in self.config.get("attention_thresholds", {}):
                    self.config["attention_thresholds"][key] = value
                elif key in self.config.get("movement_analysis", {}):
                    self.config["movement_analysis"][key] = value
                elif key in self.config.get("scoring", {}):
                    self.config["scoring"][key] = value
            
            # Update metadata
            self.config["metadata"]["current_scenario"] = scenario
            
            print(f"✓ Applied {scenario} scenario configuration")
            return True
            
        except Exception as e:
            print(f"❌ Error applying scenario {scenario}: {e}")
            return False

    def reset_to_defaults(self):
        """Reset configuration to defaults"""
        self.config = self.default_config.copy()
        print("✓ Configuration reset to defaults")

    def get_user_friendly_summary(self) -> str:
        """Get user-friendly configuration summary"""
        try:
            current_scenario = self.config["metadata"].get("current_scenario", "default")
            head_tilt = self.config["attention_thresholds"]["head_tilt_normal"]
            typing_tolerance = self.config["movement_analysis"]["typing_tolerance"]
            
            summary = f"""
FocusSense Configuration Summary:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Current Scenario: {current_scenario.upper()}
Head Tilt Tolerance: {head_tilt}° (normal work positions)
Movement Tolerance: {typing_tolerance} (typing detection)
Brief Distraction Forgiveness: {self.config["attention_thresholds"]["brief_distraction_seconds"]}s
Work Activity Bonuses: Typing +{self.config["scoring"]["typing_activity_bonus"]}%, Reading +{self.config["scoring"]["reading_position_bonus"]}%
Performance: Auto-optimization {'enabled' if self.config["performance"]["auto_optimization"] else 'disabled'}
"""
            return summary.strip()
            
        except Exception as e:
            return f"Error generating summary: {e}"

    def export_config(self, export_file: str) -> bool:
        """Export current configuration to a different file"""
        try:
            with open(export_file, 'w') as f:
                json.dump(self.config, f, indent=2)
            print(f"✓ Configuration exported to {export_file}")
            return True
        except Exception as e:
            print(f"❌ Error exporting config: {e}")
            return False

    def import_config(self, import_file: str) -> bool:
        """Import configuration from file"""
        try:
            with open(import_file, 'r') as f:
                imported_config = json.load(f)
            
            # Validate imported config
            if not isinstance(imported_config, dict):
                raise ValueError("Invalid configuration format")
            
            # Merge with current config
            self.config.update(imported_config)
            self._validate_and_update_config()
            
            print(f"✓ Configuration imported from {import_file}")
            return True
        except Exception as e:
            print(f"❌ Error importing config: {e}")
            return False

    def get_scenario_list(self) -> list:
        """Get list of available work scenarios"""
        return list(self.config.get("work_scenarios", {}).keys())

    def create_custom_scenario(self, name: str, settings: Dict[str, Any]) -> bool:
        """Create a custom work scenario"""
        try:
            if "work_scenarios" not in self.config:
                self.config["work_scenarios"] = {}
            
            self.config["work_scenarios"][name] = settings
            print(f"✓ Created custom scenario: {name}")
            return True
        except Exception as e:
            print(f"❌ Error creating scenario {name}: {e}")
            return False

    def delete_scenario(self, name: str) -> bool:
        """Delete a custom scenario"""
        try:
            if name in ["programming", "reading", "meetings", "studying"]:
                print(f"❌ Cannot delete built-in scenario: {name}")
                return False
            
            if name in self.config.get("work_scenarios", {}):
                del self.config["work_scenarios"][name]
                print(f"✓ Deleted scenario: {name}")
                return True
            else:
                print(f"⚠ Scenario not found: {name}")
                return False
        except Exception as e:
            print(f"❌ Error deleting scenario {name}: {e}")
            return False

    def validate_config(self) -> tuple[bool, list]:
        """Validate configuration and return status with any errors"""
        errors = []
        
        try:
            # Check required sections
            required_sections = ["attention_thresholds", "movement_analysis", "scoring"]
            for section in required_sections:
                if section not in self.config:
                    errors.append(f"Missing required section: {section}")
            
            # Check value ranges
            head_tilt = self.config.get("attention_thresholds", {}).get("head_tilt_normal", 0)
            if not 10 <= head_tilt <= 90:
                errors.append("head_tilt_normal must be between 10-90 degrees")
            
            typing_tolerance = self.config.get("movement_analysis", {}).get("typing_tolerance", 0)
            if not 0.05 <= typing_tolerance <= 0.5:
                errors.append("typing_tolerance must be between 0.05-0.5")
            
            return len(errors) == 0, errors
            
        except Exception as e:
            errors.append(f"Validation error: {e}")
            return False, errors

    def __str__(self) -> str:
        """String representation of config manager"""
        scenario = self.config["metadata"].get("current_scenario", "default")
        return f"ConfigManager({self.config_file}, scenario={scenario})"

    def __repr__(self) -> str:
        return self.__str__()


# Example usage and testing
if __name__ == "__main__":
    print("Testing ConfigManager...")
    
    # Initialize
    config = ConfigManager("test_config.json")
    
    # Test getting/setting values
    print(f"Head tilt threshold: {config.get('attention_thresholds', 'head_tilt_normal')}")
    
    # Test scenario update
    config.update_for_work_scenario('programming')
    print(f"After programming scenario: {config.get('movement_analysis', 'typing_tolerance')}")
    
    # Test validation
    valid, errors = config.validate_config()
    print(f"Configuration valid: {valid}")
    if errors:
        for error in errors:
            print(f"  - {error}")
    
    # Print summary
    print(config.get_user_friendly_summary())
    
    print("✓ ConfigManager test completed")