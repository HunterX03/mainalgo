"""
Indian market formatters and utilities
"""

def format_indian_currency(amount: float) -> str:
    """Format amount in Indian currency notation with ₹ symbol"""
    if amount < 0:
        return f"-₹{abs(amount):,.2f}"
    return f"₹{amount:,.2f}"

def format_lakh_crore(amount: float) -> str:
    """Convert large numbers to Lakh/Crore notation"""
    if abs(amount) >= 1e7:
        return f"₹{amount/1e7:.2f} Cr"
    elif abs(amount) >= 1e5:
        return f"₹{amount/1e5:.2f} L"
    else:
        return f"₹{amount:,.0f}"

def format_percentage(value: float, decimals: int = 2) -> str:
    """Format percentage with sign"""
    if value >= 0:
        return f"+{value:.{decimals}f}%"
    return f"{value:.{decimals}f}%"

def format_ratio(value: float) -> str:
    """Format risk-reward ratio"""
    return f"{value:.1f}:1"

def format_large_number(value: float) -> str:
    """Format large numbers with K, L, Cr suffix"""
    if abs(value) >= 1e7:
        return f"{value/1e7:.1f}Cr"
    elif abs(value) >= 1e5:
        return f"{value/1e5:.1f}L"
    elif abs(value) >= 1e3:
        return f"{value/1e3:.1f}K"
    return f"{value:.0f}"

def format_volume(volume: int) -> str:
    """Format volume in readable format"""
    if volume >= 1e7:
        return f"{volume/1e7:.2f} Cr"
    elif volume >= 1e5:
        return f"{volume/1e5:.2f} L"
    elif volume >= 1e3:
        return f"{volume/1e3:.1f} K"
    return str(volume)

def format_market_cap(market_cap: float) -> str:
    """Format market cap in Cr"""
    return f"₹{market_cap/1e7:,.0f} Cr"

def calculate_rr_ratio(entry: float, target: float, stop_loss: float) -> float:
    """Calculate risk-reward ratio"""
    risk = abs(entry - stop_loss)
    reward = abs(target - entry)
    if risk == 0:
        return 0
    return reward / risk

def format_price_zone(low: float, high: float) -> str:
    """Format price zone as range"""
    return f"₹{low:,.0f}-{high:,.0f}"
