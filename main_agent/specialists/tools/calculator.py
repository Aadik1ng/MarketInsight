"""
Financial calculation tools for ADK agents.
Pure Python functions for financial metrics and ratios.
"""

from typing import Optional, List


def calculate_yoy_growth(previous: float, current: float) -> Optional[float]:
    """
    Calculate Year-over-Year growth percentage.
    
    Args:
        previous: Previous period value
        current: Current period value
    
    Returns:
        YoY growth as percentage (e.g., 15.5 for 15.5% growth)
    """
    if previous is None or current is None or previous == 0:
        return None
    return round(((current - previous) / previous) * 100, 2)


def calculate_cagr(initial: float, final: float, years: float) -> Optional[float]:
    """
    Calculate Compound Annual Growth Rate.
    
    Args:
        initial: Initial value
        final: Final value
        years: Number of years
    
    Returns:
        CAGR as percentage
    """
    if initial is None or final is None or years is None:
        return None
    if initial <= 0 or final <= 0 or years <= 0:
        return None
    return round((((final / initial) ** (1 / years)) - 1) * 100, 2)


def calculate_profit_margin(revenue: float, profit: float) -> Optional[float]:
    """
    Calculate profit margin percentage.
    
    Args:
        revenue: Total revenue
        profit: Profit amount (net, operating, or gross)
    
    Returns:
        Profit margin as percentage
    """
    if revenue is None or profit is None or revenue == 0:
        return None
    return round((profit / revenue) * 100, 2)


def calculate_pe_ratio(price: float, eps: float) -> Optional[float]:
    """
    Calculate Price-to-Earnings ratio.
    
    Args:
        price: Stock price
        eps: Earnings per share
    
    Returns:
        P/E ratio
    """
    if price is None or eps is None or eps == 0:
        return None
    return round(price / eps, 2)


def calculate_roe(net_income: float, shareholders_equity: float) -> Optional[float]:
    """
    Calculate Return on Equity percentage.
    
    Args:
        net_income: Net income
        shareholders_equity: Shareholders' equity
    
    Returns:
        ROE as percentage
    """
    if net_income is None or shareholders_equity is None or shareholders_equity == 0:
        return None
    return round((net_income / shareholders_equity) * 100, 2)


def calculate_debt_to_equity(total_debt: float, shareholders_equity: float) -> Optional[float]:
    """
    Calculate Debt-to-Equity ratio.
    
    Args:
        total_debt: Total debt
        shareholders_equity: Shareholders' equity
    
    Returns:
        D/E ratio
    """
    if total_debt is None or shareholders_equity is None or shareholders_equity == 0:
        return None
    return round(total_debt / shareholders_equity, 2)


def calculate_current_ratio(current_assets: float, current_liabilities: float) -> Optional[float]:
    """
    Calculate Current Ratio (liquidity measure).
    
    Args:
        current_assets: Current assets
        current_liabilities: Current liabilities
    
    Returns:
        Current ratio
    """
    if current_assets is None or current_liabilities is None or current_liabilities == 0:
        return None
    return round(current_assets / current_liabilities, 2)


def calculate_rule_of_40(revenue_growth_pct: float, profit_margin_pct: float) -> Optional[float]:
    """
    Calculate Rule of 40 for SaaS companies.
    Rule of 40: Revenue Growth % + Profit Margin % should be >= 40%
    
    Args:
        revenue_growth_pct: Revenue growth percentage (e.g., 25 for 25%)
        profit_margin_pct: Profit margin percentage (e.g., 15 for 15%)
    
    Returns:
        Rule of 40 score
    """
    if revenue_growth_pct is None or profit_margin_pct is None:
        return None
    return round(revenue_growth_pct + profit_margin_pct, 2)


def calculate_rd_intensity(rd_expense: float, revenue: float) -> Optional[float]:
    """
    Calculate R&D intensity (R&D as percentage of revenue).
    Important metric for pharma and tech companies.
    
    Args:
        rd_expense: R&D expense
        revenue: Total revenue
    
    Returns:
        R&D intensity as percentage
    """
    if rd_expense is None or revenue is None or revenue == 0:
        return None
    return round((rd_expense / revenue) * 100, 2)


def calculate_fcf(operating_cash_flow: float, capital_expenditures: float) -> Optional[float]:
    """
    Calculate Free Cash Flow (FCF).
    Formula: Operating Cash Flow - Capital Expenditures
    
    Args:
        operating_cash_flow: Net cash provided by operating activities
        capital_expenditures: Capital expenditures (usually a positive number representing the spend)
        
    Returns:
        Free Cash Flow
    """
    if operating_cash_flow is None or capital_expenditures is None:
        return None
    # CapEx is often reported as a negative number in cash flow statements.
    # If it's negative, we add it (OCF + (-CapEx)). If positive, we subtract.
    # However, standard formula is OCF - CapEx.
    # We will assume the input is the MAGNITUDE of CapEx if positive, or the actual value if negative.
    # To be safe: FCF = OCF - abs(CapEx)
    return round(operating_cash_flow - abs(capital_expenditures), 2)


if __name__ == "__main__":
    # Test calculations
    print("Testing Calculator tools...")
    
    print(f"YoY Growth (100 -> 120): {calculate_yoy_growth(100, 120)}%")
    print(f"CAGR (100 -> 200 in 5 years): {calculate_cagr(100, 200, 5)}%")
    print(f"Profit Margin (1M revenue, 150K profit): {calculate_profit_margin(1000000, 150000)}%")
    print(f"Rule of 40 (25% growth, 15% margin): {calculate_rule_of_40(25, 15)}")
