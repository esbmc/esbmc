# Operational model for datetime module
# pylint: disable=function-redefined,unused-wildcard-import  # intentional stdlib shadow for ESBMC models
# pylint: disable=too-many-arguments,too-many-positional-arguments,unused-argument

from typing import Optional


def _days_in_month(year: int, month: int) -> int:
    if month == 2:
        leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
        return 29 if leap else 28
    return 30 if month in (4, 6, 9, 11) else 31


class datetime:
    """Represent a date and time."""

    def __init__(self,
                 year: int,
                 month: int,
                 day: int,
                 hour: int = 0,
                 minute: int = 0,
                 second: int = 0,
                 microsecond: int = 0):
        """Initialize a naive datetime; time fields default to 0."""
        if not 1 <= year <= 9999:
            raise ValueError("year is out of range")
        if not 1 <= month <= 12:
            raise ValueError("month must be in 1..12")
        if not 1 <= day <= _days_in_month(year, month):
            raise ValueError("day is out of range for month")
        if not 0 <= hour <= 23:
            raise ValueError("hour must be in 0..23")
        if not 0 <= minute <= 59:
            raise ValueError("minute must be in 0..59")
        if not 0 <= second <= 59:
            raise ValueError("second must be in 0..59")
        if not 0 <= microsecond <= 999999:
            raise ValueError("microsecond must be in 0..999999")
        self.year: int = year
        self.month: int = month
        self.day: int = day
        self.hour: int = hour
        self.minute: int = minute
        self.second: int = second
        self.microsecond: int = microsecond

    # Only naive datetimes are modelled, so tzinfo can only be None.
    def replace(self,
                year: Optional[int] = None,
                month: Optional[int] = None,
                day: Optional[int] = None,
                hour: Optional[int] = None,
                minute: Optional[int] = None,
                second: Optional[int] = None,
                microsecond: Optional[int] = None,
                tzinfo: None = None) -> "datetime":  # pylint: disable=redefined-outer-name
        """Return a copy with the given fields replaced."""
        if year is None:
            year = self.year
        if month is None:
            month = self.month
        if day is None:
            day = self.day
        if hour is None:
            hour = self.hour
        if minute is None:
            minute = self.minute
        if second is None:
            second = self.second
        if microsecond is None:
            microsecond = self.microsecond
        return datetime(year, month, day, hour, minute, second, microsecond)
