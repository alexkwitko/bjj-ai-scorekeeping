#!/usr/bin/env python3
"""
Interactive Schedule Configurator for BJJ AI Nightly Training
Allows easy configuration of training schedule, days, and settings
"""

import json
import os
from datetime import time, datetime
from typing import Dict, List, Any

class ScheduleConfigurator:
    def __init__(self):
        self.config_path = "config/nightly_training_config.json"
        self.config = self.load_config()
    
    def load_config(self) -> Dict[str, Any]:
        """Load existing configuration or create default"""
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f:
                return json.load(f)
        else:
            return self.get_default_config()
    
    def save_config(self):
        """Save configuration to file"""
        os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
        with open(self.config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
        print(f"✅ Configuration saved to {self.config_path}")
    
    def configure_schedule_interactive(self):
        """Interactive schedule configuration"""
        print("\n" + "="*60)
        print("🤖 BJJ AI NIGHTLY TRAINING SCHEDULE CONFIGURATOR")
        print("="*60)
        
        # Schedule time configuration
        print("\n⏰ TRAINING SCHEDULE TIME")
        print("-" * 30)
        
        current_hour = self.config['schedule']['time']['hour']
        current_minute = self.config['schedule']['time']['minute']
        print(f"Current time: {current_hour:02d}:{current_minute:02d}")
        
        while True:
            try:
                hour_input = input(f"Enter hour (0-23) [current: {current_hour}]: ").strip()
                if not hour_input:
                    hour = current_hour
                else:
                    hour = int(hour_input)
                    if not 0 <= hour <= 23:
                        raise ValueError("Hour must be between 0-23")
                break
            except ValueError as e:
                print(f"❌ Invalid input: {e}")
        
        while True:
            try:
                minute_input = input(f"Enter minute (0-59) [current: {current_minute}]: ").strip()
                if not minute_input:
                    minute = current_minute
                else:
                    minute = int(minute_input)
                    if not 0 <= minute <= 59:
                        raise ValueError("Minute must be between 0-59")
                break
            except ValueError as e:
                print(f"❌ Invalid input: {e}")
        
        self.config['schedule']['time'] = {
            "hour": hour,
            "minute": minute,
            "comment": "24-hour format: 0-23 for hour, 0-59 for minute"
        }
        
        # Days of week configuration
        print(f"\n📅 TRAINING DAYS OF WEEK")
        print("-" * 30)
        
        days = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        print("Current schedule:")
        for day, display_name in zip(days, day_names):
            status = "✅ ON" if self.config['schedule']['days_of_week'][day] else "❌ OFF"
            print(f"  {display_name}: {status}")
        
        print("\nConfigure days (y/n for each day, or press Enter to keep current):")
        
        for day, display_name in zip(days, day_names):
            current_status = self.config['schedule']['days_of_week'][day]
            current_text = "ON" if current_status else "OFF"
            
            while True:
                response = input(f"{display_name} [current: {current_text}] (y/n/Enter): ").strip().lower()
                
                if response == '':
                    # Keep current setting
                    break
                elif response in ['y', 'yes', '1', 'true', 'on']:
                    self.config['schedule']['days_of_week'][day] = True
                    break
                elif response in ['n', 'no', '0', 'false', 'off']:
                    self.config['schedule']['days_of_week'][day] = False
                    break
                else:
                    print("❌ Please enter 'y' for yes, 'n' for no, or press Enter to keep current")
        
        # Quick schedule templates
        self.show_quick_templates()
        
        # Processing limits
        self.configure_processing_limits()
        
        # Display final schedule
        self.display_schedule_summary()
        
        # Confirm and save
        if self.confirm_save():
            self.save_config()
            self.show_next_run_time()
        else:
            print("❌ Configuration not saved")
    
    def show_quick_templates(self):
        """Show quick schedule templates"""
        print(f"\n⚡ QUICK SCHEDULE TEMPLATES")
        print("-" * 30)
        print("1. Weeknights only (Mon, Tue, Wed, Thu)")
        print("2. Weekends only (Fri, Sat, Sun)")
        print("3. Every other day (Mon, Wed, Fri, Sun)")
        print("4. Daily (all days)")
        print("5. Weekend warrior (Fri, Sat, Sun)")
        print("6. Keep current settings")
        
        while True:
            try:
                choice = input("Select template (1-6) or press Enter to skip: ").strip()
                if not choice:
                    break
                
                choice = int(choice)
                if choice == 1:  # Weeknights
                    template = {'monday': True, 'tuesday': True, 'wednesday': True, 'thursday': True, 'friday': False, 'saturday': False, 'sunday': False}
                elif choice == 2:  # Weekends
                    template = {'monday': False, 'tuesday': False, 'wednesday': False, 'thursday': False, 'friday': True, 'saturday': True, 'sunday': True}
                elif choice == 3:  # Every other day
                    template = {'monday': True, 'tuesday': False, 'wednesday': True, 'thursday': False, 'friday': True, 'saturday': False, 'sunday': True}
                elif choice == 4:  # Daily
                    template = {'monday': True, 'tuesday': True, 'wednesday': True, 'thursday': True, 'friday': True, 'saturday': True, 'sunday': True}
                elif choice == 5:  # Weekend warrior
                    template = {'monday': False, 'tuesday': False, 'wednesday': False, 'thursday': False, 'friday': True, 'saturday': True, 'sunday': True}
                elif choice == 6:  # Keep current
                    break
                else:
                    raise ValueError("Choice must be 1-6")
                
                # Apply template
                for day in template:
                    self.config['schedule']['days_of_week'][day] = template[day]
                print(f"✅ Applied template {choice}")
                break
                
            except ValueError as e:
                print(f"❌ Invalid choice: {e}")
    
    def configure_processing_limits(self):
        """Configure processing limits"""
        print(f"\n🔧 PROCESSING LIMITS")
        print("-" * 30)
        
        current_max_videos = self.config['processing_limits']['max_videos_per_night']
        current_runtime = self.config['schedule']['max_runtime_hours']
        
        print(f"Current limits:")
        print(f"  Max videos per night: {current_max_videos}")
        print(f"  Max runtime hours: {current_runtime}")
        
        # Max videos
        while True:
            try:
                videos_input = input(f"Max videos per night (1-50) [current: {current_max_videos}]: ").strip()
                if not videos_input:
                    break
                videos = int(videos_input)
                if not 1 <= videos <= 50:
                    raise ValueError("Must be between 1-50")
                self.config['processing_limits']['max_videos_per_night'] = videos
                break
            except ValueError as e:
                print(f"❌ Invalid input: {e}")
        
        # Max runtime
        while True:
            try:
                runtime_input = input(f"Max runtime hours (1-12) [current: {current_runtime}]: ").strip()
                if not runtime_input:
                    break
                runtime = int(runtime_input)
                if not 1 <= runtime <= 12:
                    raise ValueError("Must be between 1-12")
                self.config['schedule']['max_runtime_hours'] = runtime
                break
            except ValueError as e:
                print(f"❌ Invalid input: {e}")
    
    def display_schedule_summary(self):
        """Display final schedule summary"""
        print(f"\n📋 SCHEDULE SUMMARY")
        print("="*40)
        
        # Training time
        hour = self.config['schedule']['time']['hour']
        minute = self.config['schedule']['time']['minute']
        time_12hr = datetime.strptime(f"{hour:02d}:{minute:02d}", "%H:%M").strftime("%I:%M %p")
        print(f"⏰ Training Time: {hour:02d}:{minute:02d} ({time_12hr})")
        
        # Active days
        active_days = []
        for day, enabled in self.config['schedule']['days_of_week'].items():
            if enabled and day != 'comment':
                active_days.append(day.capitalize())
        
        if active_days:
            print(f"📅 Active Days: {', '.join(active_days)}")
        else:
            print(f"📅 Active Days: None (training disabled)")
        
        # Processing limits
        max_videos = self.config['processing_limits']['max_videos_per_night']
        max_runtime = self.config['schedule']['max_runtime_hours']
        print(f"📊 Max Videos: {max_videos} per night")
        print(f"⏱️  Max Runtime: {max_runtime} hours")
        
        # Next run calculation
        print("="*40)
    
    def confirm_save(self) -> bool:
        """Confirm save configuration"""
        while True:
            response = input("\n💾 Save this configuration? (y/n): ").strip().lower()
            if response in ['y', 'yes']:
                return True
            elif response in ['n', 'no']:
                return False
            else:
                print("❌ Please enter 'y' for yes or 'n' for no")
    
    def show_next_run_time(self):
        """Calculate and show next scheduled run time"""
        from datetime import datetime, timedelta
        
        now = datetime.now()
        hour = self.config['schedule']['time']['hour']
        minute = self.config['schedule']['time']['minute']
        
        # Find next active day
        days = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']
        current_day = now.weekday()  # 0 = Monday
        
        for i in range(8):  # Check next 7 days
            check_day = (current_day + i) % 7
            day_name = days[check_day]
            
            if self.config['schedule']['days_of_week'][day_name]:
                next_date = now + timedelta(days=i)
                next_run = next_date.replace(hour=hour, minute=minute, second=0, microsecond=0)
                
                # If it's today but time has passed, move to next occurrence
                if i == 0 and next_run <= now:
                    continue
                
                print(f"\n🎯 NEXT SCHEDULED RUN:")
                print(f"   {next_run.strftime('%A, %B %d, %Y at %I:%M %p')}")
                print(f"   ({next_run.strftime('%Y-%m-%d %H:%M:%S')})")
                
                # Time until next run
                time_diff = next_run - now
                days_until = time_diff.days
                hours_until = time_diff.seconds // 3600
                minutes_until = (time_diff.seconds % 3600) // 60
                
                if days_until > 0:
                    print(f"   ⏳ In {days_until} days, {hours_until} hours, {minutes_until} minutes")
                elif hours_until > 0:
                    print(f"   ⏳ In {hours_until} hours, {minutes_until} minutes")
                else:
                    print(f"   ⏳ In {minutes_until} minutes")
                
                break
        else:
            print("\n❌ No active days scheduled - training will not run automatically")
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            "schedule": {
                "enabled": True,
                "time": {"hour": 2, "minute": 0},
                "days_of_week": {
                    "monday": True, "tuesday": False, "wednesday": True,
                    "thursday": False, "friday": True, "saturday": False, "sunday": True
                },
                "max_runtime_hours": 6
            },
            "processing_limits": {
                "max_videos_per_night": 8
            }
        }

def main():
    """Main configuration interface"""
    configurator = ScheduleConfigurator()
    
    print("🤖 BJJ AI Nightly Training Configurator")
    print("Choose an option:")
    print("1. Configure schedule interactively")
    print("2. Show current schedule")
    print("3. Show next run time")
    print("4. Exit")
    
    while True:
        try:
            choice = input("\nEnter choice (1-4): ").strip()
            
            if choice == '1':
                configurator.configure_schedule_interactive()
                break
            elif choice == '2':
                configurator.display_schedule_summary()
                break
            elif choice == '3':
                configurator.show_next_run_time()
                break
            elif choice == '4':
                print("👋 Goodbye!")
                break
            else:
                print("❌ Invalid choice. Please enter 1-4")
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()