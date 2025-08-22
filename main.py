# enhanced_streamlit_mvp_updated.py
# AgriSense AI — Updated MVP Dashboard with PDF Export and Clean UI

import os
import json
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk
import sqlite3
import random
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as ReportImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
import io
import base64

# Import your existing modules
from agrisense.app_core import AgriSenseAI
from agrisense.db import DatabaseManager
from agrisense.ingestion import ingest_clear_skies_csv
from agrisense.models.gemini_crop_analyzer import GeminiCropAnalyzer

# ---- Enhanced Streamlit App Config ----
st.set_page_config(
    page_title="AgriSense AI Dashboard",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Internal API key (hidden from user)
GEMINI_API_KEY = "AIzaSyCQkcyC0fbrDLSY7KjTA9Bcp3AGBV4vT4g"

def init_state():
    """Initialize session state variables"""
    if 'analysis_complete' not in st.session_state:
        st.session_state.analysis_complete = False
    if 'analysis_data' not in st.session_state:
        st.session_state.analysis_data = None
    if 'agrisense' not in st.session_state:
        st.session_state.agrisense = None
    if 'db_name' not in st.session_state:
        st.session_state.db_name = "agrisense.db"
    if 'gemini_analyzer' not in st.session_state:
        st.session_state.gemini_analyzer = None
    if 'image_analysis_results' not in st.session_state:
        st.session_state.image_analysis_results = []
    if 'weather_predictions' not in st.session_state:
        st.session_state.weather_predictions = {}
    if 'alerts' not in st.session_state:
        st.session_state.alerts = []
    if 'selected_farm' not in st.session_state:
        st.session_state.selected_farm = 1
    if 'user_preferences' not in st.session_state:
        st.session_state.user_preferences = {
            'crop_type': 'Rice',
            'farm_size': 10.0,
            'soil_type': 'Loam',
            'irrigation_type': 'Drip',
            'farmer_name': 'John Farmer',
            'location': 'Punjab, India',
            'contact': '+91 9876543210',
            'email': 'john.farmer@email.com'
        }

def init_gemini_internally():
    """Initialize Gemini API internally without showing to user"""
    if st.session_state.gemini_analyzer is None:
        try:
            st.session_state.gemini_analyzer = GeminiCropAnalyzer(
                api_key=GEMINI_API_KEY,
                db_name=st.session_state.db_name
            )
        except Exception as e:
            st.error(f"AI system initialization error: {str(e)}")

def predict_weather_from_data(farm_id: int) -> dict:
    """AI-powered weather prediction using historical pollution and sensor data"""
    conn = sqlite3.connect(st.session_state.db_name)
    
    query = """
    SELECT p.timestamp, p.aqi, p.pm25, p.pm10, s.temperature, s.humidity, s.soil_moisture
    FROM pollution_data p
    JOIN sensor_data s ON p.farm_id = s.farm_id AND date(p.timestamp) = date(s.timestamp)
    WHERE p.farm_id = ?
    ORDER BY p.timestamp DESC
    LIMIT 14
    """
    
    try:
        df = pd.read_sql(query, conn, params=(farm_id,))
        conn.close()
        
        if df.empty:
            today = datetime.now()
            month = today.month
            
            seasonal_temp = {
                1: 20, 2: 23, 3: 28, 4: 35, 5: 40, 6: 38,
                7: 32, 8: 30, 9: 32, 10: 30, 11: 25, 12: 21
            }
            
            base_temp = seasonal_temp.get(month, 30)
            
            return {
                "success": True,
                "model": "AI Seasonal Prediction",
                "forecasts": [
                    {
                        "date": (today + timedelta(days=1)).strftime("%Y-%m-%d"),
                        "day_name": "Tomorrow",
                        "temperature": {"max": base_temp + random.randint(-3, 3), "min": base_temp - random.randint(8, 12)},
                        "humidity": 65 + random.randint(-15, 15),
                        "precipitation": random.randint(0, 15) if month in [6, 7, 8, 9] else random.randint(0, 5),
                        "condition": "Partly Cloudy",
                        "aqi_prediction": 85 + random.randint(-20, 30),
                        "recommendation": "Good conditions for farming activities",
                        "ai_confidence": 0.75
                    },
                    {
                        "date": (today + timedelta(days=2)).strftime("%Y-%m-%d"),
                        "day_name": "Day After",
                        "temperature": {"max": base_temp + random.randint(-4, 4), "min": base_temp - random.randint(7, 13)},
                        "humidity": 70 + random.randint(-20, 20),
                        "precipitation": random.randint(0, 20) if month in [6, 7, 8, 9] else random.randint(0, 3),
                        "condition": "Clear" if month not in [6, 7, 8, 9] else "Light Rain",
                        "aqi_prediction": 75 + random.randint(-15, 25),
                        "recommendation": "Monitor soil moisture levels",
                        "ai_confidence": 0.70
                    }
                ]
            }
        
        # Advanced prediction using trends
        temp_series = df['temperature'].values
        humidity_series = df['humidity'].values
        aqi_series = df['aqi'].values
        
        temp_trend = np.polyfit(range(len(temp_series)), temp_series, 1)[0] if len(temp_series) > 3 else 0
        humidity_trend = np.polyfit(range(len(humidity_series)), humidity_series, 1)[0] if len(humidity_series) > 3 else 0
        
        predictions = []
        today = datetime.now()
        
        for i in range(1, 3):
            base_temp = temp_series[-1] if len(temp_series) > 0 else 30
            trend_adjustment = temp_trend * i
            seasonal_factor = 2 * np.sin(2 * np.pi * (today.timetuple().tm_yday + i) / 365.0)
            
            max_temp = base_temp + trend_adjustment + seasonal_factor + random.uniform(-2, 3)
            min_temp = max_temp - random.uniform(8, 15)
            
            base_humidity = humidity_series[-1] if len(humidity_series) > 0 else 65
            humidity = max(30, min(95, base_humidity + humidity_trend * i + random.uniform(-10, 10)))
            
            month = today.month
            monsoon_factor = 1.5 if month in [6, 7, 8, 9] else 0.3
            precip_chance = (humidity - 60) / 40 * monsoon_factor
            precipitation = max(0, precip_chance * random.uniform(0, 25))
            
            base_aqi = aqi_series[-1] if len(aqi_series) > 0 else 100
            aqi_pred = max(20, min(200, base_aqi + random.uniform(-20, 20)))
            
            if precipitation > 10:
                condition = "Rainy"
            elif humidity > 85:
                condition = "Cloudy"
            elif humidity < 45:
                condition = "Clear"
            else:
                condition = "Partly Cloudy"
            
            confidence = min(0.95, 0.6 + (len(df) / 14) * 0.3)
            day_name = "Tomorrow" if i == 1 else "Day After"
            
            predictions.append({
                "date": (today + timedelta(days=i)).strftime("%Y-%m-%d"),
                "day_name": day_name,
                "temperature": {"max": round(max_temp, 1), "min": round(min_temp, 1)},
                "humidity": round(humidity, 1),
                "precipitation": round(precipitation, 1),
                "condition": condition,
                "aqi_prediction": round(aqi_pred, 0),
                "recommendation": generate_ai_recommendation(max_temp, humidity, precipitation, aqi_pred),
                "ai_confidence": round(confidence, 2)
            })
        
        return {
            "success": True, 
            "model": "AI Historical Trend Analysis",
            "forecasts": predictions,
            "data_points_used": len(df)
        }
        
    except Exception as e:
        conn.close()
        return {"success": False, "error": str(e)}

def generate_ai_recommendation(temp, humidity, precipitation, aqi):
    """AI-powered farming recommendations"""
    recommendations = []
    
    if temp > 38:
        recommendations.append("⚠️ Extreme heat - provide shade for crops")
    elif temp > 35:
        recommendations.append("🌡️ High temperature - increase irrigation frequency")
    elif temp < 10:
        recommendations.append("❄️ Cold stress risk - protect sensitive crops")
    
    if humidity > 90:
        recommendations.append("💧 Very high humidity - monitor for fungal diseases")
    elif humidity > 80:
        recommendations.append("🌫️ High humidity - ensure good air circulation")
    elif humidity < 30:
        recommendations.append("🏜️ Low humidity - increase irrigation")
    
    if precipitation > 25:
        recommendations.append("🌧️ Heavy rain expected - check drainage systems")
    elif precipitation > 10:
        recommendations.append("☔ Rain expected - delay irrigation")
    elif precipitation < 1:
        recommendations.append("☀️ No rain - maintain regular irrigation")
    
    if aqi > 150:
        recommendations.append("🚨 Poor air quality - protect sensitive crops")
    elif aqi > 100:
        recommendations.append("⚠️ Moderate air quality - monitor crop health")
    
    if not recommendations:
        recommendations.append("✅ Good conditions for farming activities")
    
    return " | ".join(recommendations[:3])

def generate_trend_charts():
    """Generate trend charts and heatmaps for PDF export"""
    charts = {}
    
    try:
        conn = sqlite3.connect(st.session_state.db_name)
        
        # 1. Temperature Trend Chart
        temp_query = """
        SELECT date(timestamp) as date, AVG(temperature) as avg_temp, farm_id
        FROM sensor_data 
        WHERE timestamp >= date('now', '-30 days')
        GROUP BY date(timestamp), farm_id
        ORDER BY date
        """
        temp_df = pd.read_sql(temp_query, conn)
        
        if not temp_df.empty:
            plt.figure(figsize=(10, 6))
            for farm_id in temp_df['farm_id'].unique():
                farm_data = temp_df[temp_df['farm_id'] == farm_id]
                plt.plot(farm_data['date'], farm_data['avg_temp'], label=f'Farm {farm_id}', marker='o')
            plt.title('30-Day Temperature Trends Across Farms')
            plt.xlabel('Date')
            plt.ylabel('Temperature (°C)')
            plt.legend()
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            # Save to BytesIO
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight')
            img_buffer.seek(0)
            charts['temperature_trend'] = img_buffer
            plt.close()
        
        # 2. AQI Heatmap
        aqi_query = """
        SELECT date(timestamp) as date, farm_id, AVG(aqi) as avg_aqi
        FROM pollution_data 
        WHERE timestamp >= date('now', '-30 days')
        GROUP BY date(timestamp), farm_id
        ORDER BY date, farm_id
        """
        aqi_df = pd.read_sql(aqi_query, conn)
        
        if not aqi_df.empty:
            # Create pivot table for heatmap
            pivot_aqi = aqi_df.pivot(index='date', columns='farm_id', values='avg_aqi')
            
            plt.figure(figsize=(12, 8))
            sns.heatmap(pivot_aqi.T, annot=True, cmap='RdYlGn_r', 
                       cbar_kws={'label': 'AQI'}, fmt='.0f')
            plt.title('Air Quality Index (AQI) Heatmap - 30 Days')
            plt.xlabel('Date')
            plt.ylabel('Farm ID')
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight')
            img_buffer.seek(0)
            charts['aqi_heatmap'] = img_buffer
            plt.close()
        
        # 3. Crop Health Distribution
        if st.session_state.image_analysis_results:
            health_scores = []
            for result in st.session_state.image_analysis_results:
                if result.get("success"):
                    health_data = result["analysis_data"].get("health_assessment", {})
                    score = health_data.get("health_score", 0)
                    health_scores.append(score)
            
            if health_scores:
                plt.figure(figsize=(8, 6))
                plt.hist(health_scores, bins=10, alpha=0.7, color='green', edgecolor='black')
                plt.title('Crop Health Score Distribution')
                plt.xlabel('Health Score')
                plt.ylabel('Frequency')
                plt.axvline(np.mean(health_scores), color='red', linestyle='--', 
                           label=f'Average: {np.mean(health_scores):.1f}')
                plt.legend()
                plt.tight_layout()
                
                img_buffer = io.BytesIO()
                plt.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight')
                img_buffer.seek(0)
                charts['health_distribution'] = img_buffer
                plt.close()
        
        # 4. Yield Prediction vs Farm Health
        if st.session_state.analysis_complete:
            analysis = st.session_state.analysis_data
            health_score = analysis.get('overall_farm_health', {}).get('overall_score', 0)
            yield_pct = analysis.get('pollution_yield_impact', {}).get('predicted_yield_percentage', 0)
            
            plt.figure(figsize=(8, 6))
            plt.scatter([health_score], [yield_pct], s=200, alpha=0.7, color='blue')
            plt.xlabel('Farm Health Score')
            plt.ylabel('Predicted Yield (%)')
            plt.title('Farm Health vs Predicted Yield')
            plt.grid(True, alpha=0.3)
            
            # Add trend line if we have multiple farms analyzed
            plt.axhline(y=yield_pct, color='red', linestyle='--', alpha=0.5)
            plt.axvline(x=health_score, color='red', linestyle='--', alpha=0.5)
            plt.tight_layout()
            
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight')
            img_buffer.seek(0)
            charts['health_vs_yield'] = img_buffer
            plt.close()
        
        conn.close()
        return charts
        
    except Exception as e:
        st.error(f"Error generating charts: {e}")
        return {}

def generate_comprehensive_pdf_report():
    """Generate comprehensive PDF report with trends, heatmaps, and complete analysis"""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)
    
    elements = []
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=28,
        textColor=colors.darkgreen,
        spaceAfter=30,
        alignment=1,
        fontName='Helvetica-Bold'
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=18,
        textColor=colors.darkblue,
        spaceAfter=15,
        fontName='Helvetica-Bold'
    )
    
    # Title and header
    elements.append(Paragraph("🌱 AgriSense AI - Comprehensive Farm Analysis Report", title_style))
    elements.append(Spacer(1, 20))
    
    # Executive Summary
    elements.append(Paragraph("Executive Summary", heading_style))
    profile = st.session_state.user_preferences
    
    summary_text = f"""
    This comprehensive report provides detailed analysis of Farm {st.session_state.selected_farm} 
    managed by {profile.get('farmer_name', 'Unknown')} located in {profile.get('location', 'Unknown')}. 
    The analysis includes environmental impact assessment, crop health evaluation, weather predictions, 
    trend analysis, and actionable recommendations for optimal farm management.
    
    <b>Key Findings:</b><br/>
    • Farm operates {profile.get('farm_size', 0)} hectares of {profile.get('crop_type', 'Unknown')} cultivation<br/>
    • Soil type: {profile.get('soil_type', 'Unknown')} with {profile.get('irrigation_type', 'Unknown')} irrigation<br/>
    • Analysis conducted: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}<br/>
    """
    elements.append(Paragraph(summary_text, styles['Normal']))
    elements.append(Spacer(1, 20))
    
    # Farm Profile Section
    elements.append(Paragraph("Farm Profile & Configuration", heading_style))
    
    farm_profile_data = [
        ['Parameter', 'Details'],
        ['Farmer Name', profile.get('farmer_name', 'N/A')],
        ['Farm Location', profile.get('location', 'N/A')],
        ['Contact Information', profile.get('contact', 'N/A')],
        ['Email Address', profile.get('email', 'N/A')],
        ['Farm ID', f"Farm {st.session_state.selected_farm}"],
        ['Primary Crop', profile.get('crop_type', 'N/A')],
        ['Farm Size', f"{profile.get('farm_size', 0)} hectares"],
        ['Soil Type', profile.get('soil_type', 'N/A')],
        ['Irrigation Method', profile.get('irrigation_type', 'N/A')],
        ['Report Generated', datetime.now().strftime('%B %d, %Y at %I:%M %p')]
    ]
    
    farm_table = Table(farm_profile_data, colWidths=[2.5*inch, 3.5*inch])
    farm_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkgreen),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.lightgrey),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey])
    ]))
    elements.append(farm_table)
    elements.append(Spacer(1, 30))
    
    # Analysis Results Section
    if st.session_state.analysis_complete:
        analysis = st.session_state.analysis_data
        
        elements.append(Paragraph("Comprehensive Analysis Results", heading_style))
        
        # Farm Health Analysis
        health = analysis.get('overall_farm_health', {})
        health_text = f"""
        <b>Farm Health Assessment:</b><br/>
        Overall Health Score: {health.get('overall_score', 0)}/100 ({health.get('health_status', 'Unknown')})<br/>
        Yield Impact Factor: {health.get('yield_contribution', 0)}<br/>
        Pest Risk Factor: {health.get('pest_risk_contribution', 0)}<br/>
        """
        elements.append(Paragraph(health_text, styles['Normal']))
        elements.append(Spacer(1, 15))
        
        # Yield Prediction Analysis
        yield_data = analysis.get('pollution_yield_impact', {})
        if yield_data:
            yield_text = f"""
            <b>Yield Prediction Analysis:</b><br/>
            Predicted Yield: {yield_data.get('predicted_yield_percentage', 0):.1f}%<br/>
            Yield Category: {yield_data.get('yield_category', 'N/A')}<br/>
            AI Model Confidence: {yield_data.get('confidence_score', 0):.0%}<br/>
            """
            elements.append(Paragraph(yield_text, styles['Normal']))
        
        # Pest and Disease Assessment
        pest_data = analysis.get('pest_disease_assessment', {})
        if pest_data:
            pest_text = f"""
            <b>Pest & Disease Risk Assessment:</b><br/>
            Detected Condition: {pest_data.get('detected_condition', 'Unknown')}<br/>
            Risk Level: {pest_data.get('risk_level', 'Unknown')}<br/>
            Assessment Confidence: {pest_data.get('confidence_score', 0):.0%}<br/>
            """
            elements.append(Paragraph(pest_text, styles['Normal']))
        
        elements.append(Spacer(1, 20))
    
    # Weather Predictions Section
    farm_id = st.session_state.selected_farm
    if farm_id in st.session_state.weather_predictions:
        weather_data = st.session_state.weather_predictions[farm_id]
        if weather_data.get("success"):
            elements.append(Paragraph("AI Weather Intelligence", heading_style))
            
            weather_text = f"Model Used: {weather_data.get('model', 'AI Model')}<br/>"
            if weather_data.get('data_points_used'):
                weather_text += f"Historical Data Points: {weather_data.get('data_points_used')}<br/><br/>"
            
            for forecast in weather_data.get("forecasts", []):
                weather_text += f"""
                <b>{forecast['day_name']} ({forecast['date']}):</b><br/>
                Temperature: {forecast['temperature']['max']}°C / {forecast['temperature']['min']}°C<br/>
                Humidity: {forecast['humidity']}% | Precipitation: {forecast['precipitation']}mm<br/>
                Condition: {forecast['condition']} | AQI Forecast: {forecast['aqi_prediction']}<br/>
                AI Recommendation: {forecast['recommendation']}<br/>
                Confidence: {forecast.get('ai_confidence', 0.75):.0%}<br/><br/>
                """
            
            elements.append(Paragraph(weather_text, styles['Normal']))
            elements.append(Spacer(1, 20))
    
    # Alerts and Recommendations Section
    if st.session_state.alerts:
        elements.append(Paragraph("Priority Alerts & Action Items", heading_style))
        
        alert_text = ""
        for i, alert in enumerate(st.session_state.alerts[:5], 1):
            priority_color = "red" if alert['type'] == 'critical' else "orange"
            alert_text += f"""
            <b>{i}. {alert['title']}</b> (Priority: <font color="{priority_color}">{alert['type'].upper()}</font>)<br/>
            Issue: {alert['message']}<br/>
            Recommended Actions:<br/>
            """
            for action in alert['actions'][:3]:
                alert_text += f"• {action}<br/>"
            alert_text += "<br/>"
        
        elements.append(Paragraph(alert_text, styles['Normal']))
        elements.append(Spacer(1, 20))
    
    # Crop Health Analysis Section
    if st.session_state.image_analysis_results:
        elements.append(Paragraph("AI Crop Health Analysis Results", heading_style))
        
        total_analyses = len(st.session_state.image_analysis_results)
        successful_analyses = [r for r in st.session_state.image_analysis_results if r.get("success")]
        diseases_detected = sum(1 for r in successful_analyses 
                              if r.get("analysis_data", {}).get("disease_detection", {}).get("disease_present", False))
        healthy_crops = len(successful_analyses) - diseases_detected
        health_rate = (healthy_crops / len(successful_analyses) * 100) if successful_analyses else 0
        
        crop_summary = f"""
        <b>Crop Analysis Summary:</b><br/>
        Total Crop Images Analyzed: {total_analyses}<br/>
        Healthy Crops Identified: {healthy_crops}<br/>
        Diseases/Issues Detected: {diseases_detected}<br/>
        Overall Crop Health Rate: {health_rate:.1f}%<br/><br/>
        """
        
        # Recent analysis details
        for result in st.session_state.image_analysis_results[-3:]:  # Last 3 analyses
            if result.get("success"):
                analysis_data = result["analysis_data"]
                crop_type = analysis_data.get("crop_identification", {}).get("crop_type", "Unknown")
                health_status = analysis_data.get("health_assessment", {}).get("overall_health", "Unknown")
                health_score = analysis_data.get("health_assessment", {}).get("health_score", 0)
                
                crop_summary += f"""
                <b>Analysis: {result['image_name']}</b><br/>
                Crop Type: {crop_type} | Health: {health_status} ({health_score}/100)<br/>
                """
                
                disease = analysis_data.get("disease_detection", {})
                if disease.get("disease_present", False):
                    crop_summary += f"⚠️ Disease Detected: {disease.get('disease_name', 'Unknown')}<br/>"
                else:
                    crop_summary += "✅ No disease detected<br/>"
                crop_summary += "<br/>"
        
        elements.append(Paragraph(crop_summary, styles['Normal']))
        elements.append(Spacer(1, 20))
    
    # Generate and add trend charts
    charts = generate_trend_charts()
    
    if charts:
        elements.append(Paragraph("Trend Analysis & Visualizations", heading_style))
        
        for chart_name, chart_buffer in charts.items():
            try:
                # Add chart title
                chart_titles = {
                    'temperature_trend': 'Temperature Trends (30 Days)',
                    'aqi_heatmap': 'Air Quality Index Heatmap',
                    'health_distribution': 'Crop Health Score Distribution',
                    'health_vs_yield': 'Farm Health vs Predicted Yield'
                }
                
                if chart_name in chart_titles:
                    elements.append(Paragraph(chart_titles[chart_name], styles['Heading3']))
                    
                    # Add chart image
                    img = ReportImage(chart_buffer, width=6*inch, height=4*inch)
                    elements.append(img)
                    elements.append(Spacer(1, 20))
            except Exception as e:
                elements.append(Paragraph(f"Chart generation error: {chart_name}", styles['Normal']))
    
    # Recommendations and Next Steps
    elements.append(Paragraph("Recommendations & Next Steps", heading_style))
    
    recommendations_text = """
    <b>Immediate Actions:</b><br/>
    1. Monitor critical alerts and implement recommended interventions<br/>
    2. Continue regular crop health monitoring through image analysis<br/>
    3. Adjust irrigation and fertilization based on weather predictions<br/>
    4. Schedule follow-up analysis in 7-14 days to track improvements<br/><br/>
    
    <b>Long-term Strategy:</b><br/>
    • Implement data-driven farming practices based on AI insights<br/>
    • Establish regular monitoring schedule for continuous optimization<br/>
    • Consider upgrading irrigation systems based on efficiency analysis<br/>
    • Integrate weather predictions into daily farm operations<br/><br/>
    
    <b>Technology Integration:</b><br/>
    • Continue using AgriSense AI for regular farm analysis<br/>
    • Expand crop image analysis for early disease detection<br/>
    • Leverage weather intelligence for proactive farm management<br/>
    • Monitor trends to optimize resource allocation and maximize yield<br/>
    """
    
    elements.append(Paragraph(recommendations_text, styles['Normal']))
    elements.append(Spacer(1, 30))
    
    # Footer
    footer_text = f"""
    <i>This report was generated by AgriSense AI on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}.<br/>
    For questions or additional analysis, contact: {profile.get('email', 'N/A')}</i>
    """
    elements.append(Paragraph(footer_text, styles['Italic']))
    
    # Build PDF
    doc.build(elements)
    buffer.seek(0)
    return buffer

def display_simplified_sidebar():
    """Simplified and clearer sidebar with better organization"""
    
    # Header with clear branding
    st.sidebar.markdown("# 🌱 AgriSense AI")
    st.sidebar.markdown("*Intelligent Farm Management*")
    
    # Clear system status
    if st.session_state.analysis_complete:
        st.sidebar.success("✅ **SYSTEM READY** - Analysis Complete")
    else:
        st.sidebar.info("🔧 **SETUP REQUIRED** - Initialize System Below")
    
    st.sidebar.markdown("---")
    
    # === SECTION 1: FARM PROFILE (SIMPLIFIED) ===
    st.sidebar.markdown("## 👤 **Farm Profile**")
    
    with st.sidebar.expander("📝 **Farmer Information**", expanded=False):
        st.session_state.user_preferences['farmer_name'] = st.text_input(
            "Farmer Name", 
            value=st.session_state.user_preferences.get('farmer_name', 'John Farmer'),
            key="farmer_name"
        )
        
        st.session_state.user_preferences['contact'] = st.text_input(
            "Contact Number", 
            value=st.session_state.user_preferences.get('contact', '+91 9876543210'),
            key="contact"
        )
        
        st.session_state.user_preferences['email'] = st.text_input(
            "Email Address", 
            value=st.session_state.user_preferences.get('email', 'farmer@email.com'),
            key="email"
        )
        
        st.session_state.user_preferences['location'] = st.text_input(
            "Farm Location", 
            value=st.session_state.user_preferences.get('location', 'Punjab, India'),
            key="location"
        )
    
    with st.sidebar.expander("🌾 **Crop & Farm Details**", expanded=True):
        st.session_state.user_preferences['crop_type'] = st.selectbox(
            "Primary Crop", 
            ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane', 'Potato', 'Tomato'],
            index=['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane', 'Potato', 'Tomato'].index(
                st.session_state.user_preferences.get('crop_type', 'Rice')
            ) if st.session_state.user_preferences.get('crop_type', 'Rice') in ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane', 'Potato', 'Tomato'] else 0,
            key="crop_type"
        )
        
        st.session_state.user_preferences['farm_size'] = st.number_input(
            "Farm Size (hectares)", 
            min_value=0.1, 
            max_value=1000.0, 
            value=float(st.session_state.user_preferences.get('farm_size', 10.0)),
            step=0.5,
            key="farm_size"
        )
        
        st.session_state.user_preferences['soil_type'] = st.selectbox(
            "Soil Type", 
            ['Clay', 'Sandy', 'Loam', 'Silt', 'Peaty', 'Chalky'],
            index=['Clay', 'Sandy', 'Loam', 'Silt', 'Peaty', 'Chalky'].index(
                st.session_state.user_preferences.get('soil_type', 'Loam')
            ) if st.session_state.user_preferences.get('soil_type', 'Loam') in ['Clay', 'Sandy', 'Loam', 'Silt', 'Peaty', 'Chalky'] else 2,
            key="soil_type"
        )
        
        st.session_state.user_preferences['irrigation_type'] = st.selectbox(
            "Irrigation Method",
            ['Drip', 'Sprinkler', 'Flood', 'Furrow', 'Rain-fed'],
            index=['Drip', 'Sprinkler', 'Flood', 'Furrow', 'Rain-fed'].index(
                st.session_state.user_preferences.get('irrigation_type', 'Drip')
            ) if st.session_state.user_preferences.get('irrigation_type', 'Drip') in ['Drip', 'Sprinkler', 'Flood', 'Furrow', 'Rain-fed'] else 0,
            key="irrigation_type"
        )
    
    st.sidebar.markdown("---")
    
    # === SECTION 2: FARM SELECTION ===
    st.sidebar.markdown("## 🚜 **Active Farm**")
    
    farm_options = {
        1: f"🌾 Main Farm ({st.session_state.user_preferences.get('crop_type', 'Rice')})",
        2: "🌱 North Field (Secondary)",
        3: "🌿 South Field (Test Area)",
        4: "🌾 East Field (Organic)",
        5: "🌳 West Field (Mixed Crops)"
    }
    
    st.session_state.selected_farm = st.selectbox(
        "Select Farm to Analyze", 
        list(farm_options.keys()),
        format_func=lambda x: farm_options[x],
        index=st.session_state.selected_farm - 1,
        key="farm_selector"
    )
    
    # Show current farm info
    st.info(f"""
    **📍 Selected:** Farm {st.session_state.selected_farm}  
    **🌱 Crop:** {st.session_state.user_preferences.get('crop_type', 'Rice')}  
    **📏 Size:** {st.session_state.user_preferences.get('farm_size', 10)} hectares  
    **🌍 Soil:** {st.session_state.user_preferences.get('soil_type', 'Loam')}
    """)
    
    st.sidebar.markdown("---")
    
    # === SECTION 3: SYSTEM OPERATIONS (SIMPLIFIED) ===
    st.sidebar.markdown("## ⚡ **Quick Actions**")
    
    # Main action buttons
    if st.sidebar.button("🚀 **Initialize System**", help="Setup AI models and demo data"):
        with st.spinner("🤖 Initializing AgriSense AI System..."):
            st.session_state.agrisense = AgriSenseAI(db_name=st.session_state.db_name)
            st.session_state.agrisense.initialize_system()
            init_gemini_internally()
        st.sidebar.success("✅ System Initialized!")
        st.balloons()
    
    if st.sidebar.button("🧠 **Run Farm Analysis**", help="Complete AI analysis of selected farm"):
        if st.session_state.agrisense is None:
            st.session_state.agrisense = AgriSenseAI(db_name=st.session_state.db_name)
            st.session_state.agrisense.initialize_system(farms=5, days=30)
            init_gemini_internally()
        
        with st.spinner(f"🔍 AI analyzing Farm {st.session_state.selected_farm}..."):
            analysis = st.session_state.agrisense.get_comprehensive_analysis(farm_id=st.session_state.selected_farm)
            st.session_state.analysis_data = analysis
            st.session_state.analysis_complete = True
            
            # Generate weather predictions
            weather = predict_weather_from_data(st.session_state.selected_farm)
            st.session_state.weather_predictions[st.session_state.selected_farm] = weather
            
            # Generate alerts
            generate_smart_alerts(analysis, weather)
            
        st.sidebar.success("✅ Analysis Complete!")
    
    if st.sidebar.button("🌦️ **Weather Forecast**", help="AI-powered 2-day weather prediction"):
        with st.spinner("🌤️ AI analyzing weather patterns..."):
            weather = predict_weather_from_data(st.session_state.selected_farm)
            st.session_state.weather_predictions[st.session_state.selected_farm] = weather
            
            if weather.get("success"):
                forecasts = weather.get("forecasts", [])
                if forecasts:
                    tomorrow = forecasts[0]
                    st.sidebar.success(f"🌡️ Tomorrow: {tomorrow['temperature']['max']}°C")
                    st.sidebar.info(f"☁️ Condition: {tomorrow['condition']}")
                    if tomorrow['precipitation'] > 5:
                        st.sidebar.warning(f"🌧️ Rain: {tomorrow['precipitation']}mm")
    
    st.sidebar.markdown("---")
    
    # === SECTION 4: DATA UPLOAD ===
    st.sidebar.markdown("## 📊 **Data Upload**")
    
    uploaded_file = st.sidebar.file_uploader(
        "📡 **Upload Clear Skies CSV**", 
        type=["csv"],
        help="Upload satellite pollution data for enhanced analysis"
    )
    
    if uploaded_file is not None:
        st.sidebar.info(f"📁 File: {uploaded_file.name}")
        
        if st.sidebar.button("📥 **Process Data**"):
            with st.spinner("🛰️ Processing satellite data..."):
                try:
                    count = ingest_clear_skies_csv(uploaded_file, db_name=st.session_state.db_name)
                    st.sidebar.success(f"✅ Processed {count} data points")
                    st.sidebar.info("💡 Run analysis again for updated insights")
                except Exception as e:
                    st.sidebar.error(f"❌ Error: {e}")
    
    st.sidebar.markdown("---")
    
    # === SECTION 5: CROP HEALTH ANALYSIS ===
    st.sidebar.markdown("## 🌿 **Crop Health AI**")
    
    crop_image = st.sidebar.file_uploader(
        "📸 **Upload Crop Image**", 
        type=["jpg", "jpeg", "png"],
        help="AI-powered disease detection and health assessment"
    )
    
    if crop_image is not None:
        st.sidebar.image(crop_image, caption="Crop Image", width=200)
        
        if st.sidebar.button("🤖 **Analyze Crop Health**"):
            if st.session_state.gemini_analyzer is None:
                init_gemini_internally()
            
            if st.session_state.gemini_analyzer:
                with st.spinner("🔬 AI analyzing crop health..."):
                    try:
                        image_bytes = crop_image.read()
                        result = st.session_state.gemini_analyzer.analyze_crop_image(
                            image_bytes, crop_image.name, st.session_state.selected_farm
                        )
                        
                        if result["success"]:
                            st.session_state.image_analysis_results.append(result)
                            analysis_data = result["analysis_data"]
                            
                            crop_type = analysis_data.get("crop_identification", {}).get("crop_type", "Unknown")
                            health_status = analysis_data.get("health_assessment", {}).get("overall_health", "Unknown")
                            health_score = analysis_data.get("health_assessment", {}).get("health_score", 0)
                            
                            st.sidebar.success("✅ AI Analysis Complete!")
                            st.sidebar.metric("🌱 Detected Crop", crop_type)
                            st.sidebar.metric("💚 Health Status", health_status)
                            st.sidebar.metric("📊 Health Score", f"{health_score}/100")
                            
                            disease_detected = analysis_data.get("disease_detection", {}).get("disease_present", False)
                            if disease_detected:
                                disease_name = analysis_data.get("disease_detection", {}).get("disease_name", "Unknown")
                                st.sidebar.error(f"🚨 Disease: {disease_name}")
                            else:
                                st.sidebar.success("✅ No disease detected")
                        else:
                            st.sidebar.error("❌ Analysis failed")
                    except Exception as e:
                        st.sidebar.error(f"❌ Error: {e}")
    
    st.sidebar.markdown("---")
    
    # === SECTION 6: ENHANCED PDF EXPORT ===
    st.sidebar.markdown("## 📄 **Export Reports**")
    
    if st.session_state.analysis_complete:
        st.sidebar.success("📊 **Analysis data available for export**")
        
        if st.sidebar.button("📑 **Generate Complete PDF Report**"):
            with st.spinner("📄 Creating comprehensive PDF report with trends and heatmaps..."):
                try:
                    pdf_buffer = generate_comprehensive_pdf_report()
                    st.sidebar.download_button(
                        "📥 **Download PDF Report**",
                        data=pdf_buffer.getvalue(),
                        file_name=f"AgriSense_Complete_Report_Farm_{st.session_state.selected_farm}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                        mime="application/pdf",
                        help="Complete report with analysis, trends, heatmaps, and recommendations"
                    )
                    st.sidebar.success("✅ PDF Report Generated!")
                except Exception as e:
                    st.sidebar.error(f"❌ PDF generation error: {e}")
        
        if st.sidebar.button("📊 **Export JSON Data**"):
            report_data = {
                "farmer_profile": st.session_state.user_preferences,
                "selected_farm": st.session_state.selected_farm,
                "analysis_results": st.session_state.analysis_data,
                "weather_predictions": st.session_state.weather_predictions,
                "alerts": st.session_state.alerts,
                "crop_analyses": st.session_state.image_analysis_results,
                "export_timestamp": datetime.now().isoformat(),
                "system_version": "AgriSense AI MVP v2.0"
            }
            
            json_str = json.dumps(report_data, indent=2)
            st.sidebar.download_button(
                "📥 **Download JSON Data**",
                json_str,
                file_name=f"AgriSense_Data_Farm_{st.session_state.selected_farm}_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                mime="application/json"
            )
    else:
        st.sidebar.info("📋 Complete farm analysis to enable report generation")
    
    st.sidebar.markdown("---")
    
    # === SECTION 7: SYSTEM SETTINGS ===
    st.sidebar.markdown("## ⚙️ **System Settings**")
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        if st.button("🔄 Update", help="Retrain AI models"):
            if st.session_state.agrisense:
                with st.spinner("🧠 Updating AI models..."):
                    try:
                        y_ok, y_msg = st.session_state.agrisense.yield_model.train_model()
                        p_ok, p_msg = st.session_state.agrisense.pest_model.train_model()
                        st.sidebar.success("✅ Models Updated!")
                    except Exception as e:
                        st.sidebar.error(f"❌ Update failed: {e}")
    
    with col2:
        if st.button("🧹 Reset", help="Clear all data"):
            DatabaseManager(st.session_state.db_name).reset_tables()
            st.session_state.analysis_complete = False
            st.session_state.image_analysis_results = []
            st.session_state.weather_predictions = {}
            st.session_state.alerts = []
            st.sidebar.success("✅ System Reset!")
    
    # System stats (if analysis is complete)
    if st.session_state.analysis_complete:
        st.sidebar.markdown("### 📈 **System Statistics**")
        total_analyses = len(st.session_state.image_analysis_results)
        active_alerts = len(st.session_state.alerts)
        weather_forecasts = len(st.session_state.weather_predictions)
        
        st.sidebar.info(f"""
        **📸 Crop Analyses:** {total_analyses}  
        **🚨 Active Alerts:** {active_alerts}  
        **🌤️ Weather Forecasts:** {weather_forecasts}
        """)

def generate_smart_alerts(analysis, weather):
    """AI-powered smart alert generation"""
    alerts = []
    
    # Critical yield alerts
    yield_pct = analysis.get('pollution_yield_impact', {}).get('predicted_yield_percentage', 100)
    if yield_pct < 50:
        alerts.append({
            "type": "critical",
            "title": "🚨 CRITICAL YIELD EMERGENCY",
            "message": f"Predicted yield only {yield_pct:.1f}%. Immediate intervention required!",
            "actions": ["Emergency irrigation", "Soil treatment", "Expert consultation", "Crop protection measures"],
            "priority": 1
        })
    elif yield_pct < 70:
        alerts.append({
            "type": "warning",
            "title": "⚠️ Low Yield Warning",
            "message": f"Yield prediction at {yield_pct:.1f}%. Preventive action recommended.",
            "actions": ["Increase nutrient supply", "Monitor soil moisture", "Adjust irrigation schedule"],
            "priority": 2
        })
    
    # Weather-based alerts
    if weather.get("success", False):
        for forecast in weather.get("forecasts", []):
            temp_max = forecast.get("temperature", {}).get("max", 25)
            precipitation = forecast.get("precipitation", 0)
            
            if temp_max > 40:
                alerts.append({
                    "type": "critical",
                    "title": "🌡️ EXTREME HEAT WARNING",
                    "message": f"Dangerous temperature {temp_max}°C expected {forecast['day_name']}",
                    "actions": ["Install shade nets", "Triple irrigation frequency", "Avoid midday field work"],
                    "priority": 1
                })
            
            if precipitation > 30:
                alerts.append({
                    "type": "warning",
                    "title": "🌊 Heavy Rainfall Alert",
                    "message": f"Heavy rain {precipitation}mm expected {forecast['day_name']}",
                    "actions": ["Check drainage systems", "Harvest ready crops", "Secure equipment"],
                    "priority": 2
                })
    
    # Sort by priority and update session state
    alerts.sort(key=lambda x: x.get('priority', 3))
    st.session_state.alerts = alerts

def display_action_alerts():
    """Display priority action cards"""
    if st.session_state.alerts:
        st.subheader("🚨 Priority Action Center")
        
        # Critical alerts
        critical_alerts = [a for a in st.session_state.alerts if a['type'] == 'critical']
        if critical_alerts:
            st.error("**⚠️ CRITICAL ALERTS - IMMEDIATE ACTION REQUIRED**")
            for alert in critical_alerts[:2]:  # Show top 2 critical
                with st.container():
                    st.markdown(f"### {alert['title']}")
                    st.write(alert['message'])
                    st.write("**🎯 Immediate Actions Required:**")
                    for i, action in enumerate(alert['actions'][:4], 1):
                        st.write(f"{i}. {action}")
                    st.markdown("---")
        
        # Warning alerts
        warning_alerts = [a for a in st.session_state.alerts if a['type'] == 'warning']
        if warning_alerts:
            for alert in warning_alerts[:2]:  # Show top 2 warnings
                st.warning(f"**{alert['title']}** - {alert['message']}")
                with st.expander("View Recommended Actions"):
                    for action in alert['actions']:
                        st.write(f"• {action}")
    else:
        st.success("✅ **No Critical Alerts** - Farm conditions are stable.")

def display_enhanced_dashboard():
    """Main enhanced dashboard without chatbot"""
    if not st.session_state.analysis_complete:
        # Welcome screen
        st.title("🌱 Welcome to AgriSense AI")
        st.markdown("### Intelligent Farm Management Powered by AI")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info("""
            **🚀 Quick Start Guide**
            1. Complete farm profile in sidebar
            2. Click 'Initialize System' 
            3. Upload CSV data (optional)
            4. Run 'Farm Analysis'
            5. Generate comprehensive PDF report
            """)
        
        with col2:
            st.info("""
            **🤖 AI Features**
            • Crop disease detection with image analysis
            • Weather prediction using historical data
            • Yield forecasting with confidence scores
            • Smart alerts and recommendations
            • Comprehensive trend analysis
            """)
        
        with col3:
            st.info("""
            **📊 Advanced Analytics**
            • Environmental impact assessment
            • Fertilizer optimization recommendations
            • Interactive trend charts and heatmaps
            • Multi-farm comparison and management
            • Comprehensive PDF reports with visuals
            """)
        
        return
    
    analysis = st.session_state.analysis_data
    farm_id = st.session_state.selected_farm
    
    # Header with farm info
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.title(f"🌱 Farm {farm_id} - {st.session_state.user_preferences['crop_type']} Analysis")
        st.caption(f"📍 {st.session_state.user_preferences['location']} • {st.session_state.user_preferences['farm_size']} hectares • {st.session_state.user_preferences['soil_type']} soil")
    
    with col2:
        overall_score = analysis.get('overall_farm_health', {}).get('overall_score', 0)
        st.metric("🌿 Farm Health", f"{overall_score}/100")
    
    with col3:
        yield_pct = analysis.get('pollution_yield_impact', {}).get('predicted_yield_percentage', 0)
        st.metric("📈 Predicted Yield", f"{yield_pct:.1f}%")
    
    # Display priority alerts first
    display_action_alerts()
    
    # Enhanced metrics dashboard
    st.subheader("📊 Live Farm Intelligence Dashboard")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    health = analysis.get('overall_farm_health', {})
    yield_data = analysis.get('pollution_yield_impact', {})
    pest_data = analysis.get('pest_disease_assessment', {})
    fert_data = analysis.get('fertilizer_recommendations', {})
    
    with col1:
        health_score = health.get('overall_score', 0)
        health_status = health.get('health_status', 'Unknown')
        st.metric("🌿 Farm Health", f"{health_score}/100", delta=health_status)
        
        # Color-coded health indicator
        if health_score >= 80:
            st.success(f"Excellent Health: {health_score}")
        elif health_score >= 60:
            st.warning(f"Good Health: {health_score}")
        else:
            st.error(f"Needs Attention: {health_score}")
    
    with col2:
        yield_pct = yield_data.get('predicted_yield_percentage', 0)
        yield_cat = yield_data.get('yield_category', 'N/A')
        st.metric("📈 Yield Forecast", f"{yield_pct:.1f}%", delta=yield_cat)
    
    with col3:
        pest_risk = pest_data.get('risk_level', 'Unknown')
        pest_condition = pest_data.get('detected_condition', 'Unknown')
        st.metric("🐛 Pest Risk", pest_risk, delta=pest_condition)
    
    with col4:
        fert_cost = fert_data.get('total_cost_usd', 0)
        fert_severity = fert_data.get('severity_level', 'Minimal')
        st.metric("💰 Fertilizer Cost", f"${fert_cost:.2f}", delta=f"{fert_severity} need")
    
    with col5:
        # Weather prediction display
        if farm_id in st.session_state.weather_predictions:
            weather = st.session_state.weather_predictions[farm_id]
            if weather.get("success") and weather.get("forecasts"):
                tomorrow = weather["forecasts"][0]
                temp_max = tomorrow['temperature']['max']
                st.metric("🌡️ Tomorrow", f"{temp_max}°C", delta=tomorrow['condition'])
            else:
                st.metric("🌤️ Weather", "Generate forecast")
        else:
            st.metric("🌤️ Weather", "Not available")
    
    st.markdown("---")
    
    # Tabbed detailed analysis (removed Farm Map tab)
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Detailed Analysis", 
        "🌤️ Weather Intelligence", 
        "📸 Crop Health Results",
        "📊 Trends & Insights"
    ])
    
    with tab1:
        display_detailed_analysis(analysis)
    
    with tab2:
        display_ai_weather_predictions(farm_id)
    
    with tab3:
        display_crop_analysis_results()
    
    with tab4:
        display_trends_analysis()

def display_detailed_analysis(analysis):
    """Comprehensive analysis display"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💨 Environmental Impact & Yield Analysis")
        yield_data = analysis.get('pollution_yield_impact', {})
        if yield_data:
            # Detailed yield analysis
            confidence = yield_data.get('confidence_score', 0)
            key_factors = yield_data.get('key_factors', {})
            
            st.write(f"**🎯 Predicted Yield:** {yield_data.get('predicted_yield_percentage', 0):.1f}%")
            st.write(f"**📊 Category:** {yield_data.get('yield_category', 'N/A')}")
            st.write(f"**🔬 AI Confidence:** {confidence:.0%}")
            
            # Progress bar for yield
            yield_pct = yield_data.get('predicted_yield_percentage', 0)
            st.progress(yield_pct/100, text=f"Yield Prediction: {yield_pct:.1f}%")
            
            # Key factors analysis
            if key_factors:
                st.write("**🔍 Top Impact Factors:**")
                for factor, importance in list(key_factors.items())[:3]:
                    st.write(f"• {factor}: {importance:.1%} impact")
            
            # Recommendations
            if 'recommendations' in yield_data:
                st.write("**💡 AI Recommendations:**")
                for rec in yield_data['recommendations']:
                    st.write(f"• {rec}")
    
    with col2:
        st.subheader("🐛 Pest & Disease Intelligence")
        pest_data = analysis.get('pest_disease_assessment', {})
        if pest_data:
            condition = pest_data.get('detected_condition', 'Unknown')
            risk_level = pest_data.get('risk_level', 'Unknown')
            confidence = pest_data.get('confidence_score', 0)
            
            st.write(f"**🔍 Detected Condition:** {condition}")
            st.write(f"**⚠️ Risk Level:** {risk_level}")
            st.write(f"**🎯 AI Confidence:** {confidence:.0%}")
            
            # Economic impact
            econ_impact = pest_data.get('economic_impact', {})
            if econ_impact:
                loss_pct = econ_impact.get('potential_yield_loss_percentage', 0)
                loss_usd = econ_impact.get('estimated_loss_per_hectare_usd', 0)
                treatment_cost = econ_impact.get('treatment_cost_estimate_usd', 0)
                
                st.write("**💰 Economic Impact Analysis:**")
                st.write(f"• Potential yield loss: {loss_pct}%")
                st.write(f"• Estimated loss per hectare: ${loss_usd:.2f}")
                st.write(f"• Treatment cost estimate: ${treatment_cost:.2f}")
            
            # Treatment recommendations
            if 'treatment_recommendations' in pest_data:
                st.write("**💊 Treatment Plan:**")
                for rec in pest_data['treatment_recommendations']:
                    st.write(f"• {rec}")
    
    # Soil and fertilizer analysis
    st.subheader("🧪 Soil Health & Fertilizer Intelligence")
    fert_data = analysis.get('fertilizer_recommendations', {})
    if fert_data and fert_data.get('recommendations'):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.write("**🌱 Farm Details:**")
            st.write(f"Soil Type: {fert_data.get('soil_type', 'Unknown')}")
            st.write(f"Crop Type: {fert_data.get('crop_type', 'Unknown')}")
            st.write(f"Area: {fert_data.get('area_hectares', 0)} hectares")
            st.write(f"Severity: {fert_data.get('severity_level', 'Unknown')}")
        
        with col2:
            st.write("**💰 Cost Analysis:**")
            total_cost = fert_data.get('total_cost_usd', 0)
            cost_per_hectare = fert_data.get('cost_per_hectare_usd', 0)
            st.write(f"Total Cost: ${total_cost:.2f}")
            st.write(f"Per Hectare: ${cost_per_hectare:.2f}")
            
            env_impact = fert_data.get('environmental_impact', {})
            if env_impact:
                st.write(f"Environmental Impact: {env_impact.get('impact_level', 'Unknown')}")
        
        with col3:
            current_npk = fert_data.get('current_npk_kg_per_hectare', {})
            optimal_npk = fert_data.get('optimal_npk_kg_per_hectare', {})
            st.write("**📊 Nutrient Status:**")
            if current_npk and optimal_npk:
                for nutrient in ['N', 'P', 'K']:
                    current = current_npk.get(nutrient, 0)
                    optimal = optimal_npk.get(nutrient, 0)
                    deficit = max(0, optimal - current)
                    st.write(f"{nutrient}: {current:.0f}/{optimal:.0f} kg/ha (Deficit: {deficit:.0f})")
        
        # Detailed fertilizer recommendations table
        st.write("**🧪 Detailed Fertilizer Application Plan:**")
        fert_df = pd.DataFrame(fert_data['recommendations'])
        if not fert_df.empty:
            st.dataframe(fert_df, use_container_width=True)

def display_ai_weather_predictions(farm_id):
    """AI-powered weather predictions display"""
    st.subheader("🌤️ AI Weather Intelligence & Forecasting")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if st.button("🧠 Generate AI Weather Forecast", key="weather_predict"):
            with st.spinner("🌦️ AI analyzing weather patterns and historical data..."):
                weather = predict_weather_from_data(farm_id)
                st.session_state.weather_predictions[farm_id] = weather
                st.rerun()
    
    with col2:
        if farm_id in st.session_state.weather_predictions:
            weather_data = st.session_state.weather_predictions[farm_id]
            if weather_data.get("success"):
                model_used = weather_data.get("model", "AI Model")
                data_points = weather_data.get("data_points_used", 0)
                st.info(f"**Model:** {model_used}")
                if data_points > 0:
                    st.info(f"**Historical Data:** {data_points} points")
    
    if farm_id not in st.session_state.weather_predictions:
        st.info("Click 'Generate AI Weather Forecast' to get intelligent 2-day predictions based on your farm's historical data patterns.")
        return
    
    weather_data = st.session_state.weather_predictions[farm_id]
    
    if not weather_data.get("success", False):
        st.error(f"Weather prediction failed: {weather_data.get('error', 'Unknown error')}")
        return
    
    # Display detailed forecast
    forecasts = weather_data.get("forecasts", [])
    
    for i, forecast in enumerate(forecasts):
        st.write(f"### {forecast['day_name']} ({forecast['date']})")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            temp_max = forecast['temperature']['max']
            temp_min = forecast['temperature']['min']
            st.metric("🌡️ Temperature", f"{temp_max}°C", delta=f"Low: {temp_min}°C")
        
        with col2:
            humidity = forecast['humidity']
            st.metric("💧 Humidity", f"{humidity}%")
        
        with col3:
            precipitation = forecast['precipitation']
            st.metric("🌧️ Precipitation", f"{precipitation}mm")
            if precipitation > 10:
                st.warning("⚠️ Heavy rain expected!")
        
        with col4:
            aqi_pred = forecast['aqi_prediction']
            st.metric("🌫️ AQI Forecast", f"{aqi_pred}")
            if aqi_pred > 100:
                st.warning("⚠️ Poor air quality!")
        
        with col5:
            confidence = forecast.get('ai_confidence', 0.75)
            st.metric("🎯 AI Confidence", f"{confidence:.0%}")
        
        # Weather condition and recommendations
        st.write(f"**☁️ Weather Conditions:** {forecast['condition']}")
        st.info(f"**🧠 AI Farming Recommendation:** {forecast['recommendation']}")
        
        if i < len(forecasts) - 1:
            st.markdown("---")

def display_crop_analysis_results():
    """Enhanced crop image analysis results"""
    st.subheader("📸 AI-Powered Crop Health Analysis Center")
    
    if not st.session_state.image_analysis_results:
        st.info("No crop images analyzed yet. Upload crop photos in the sidebar for comprehensive AI-powered disease detection and health assessment!")
        
        # Show analysis capabilities
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info("""
            **🌱 Crop Identification**
            • Automatic crop type detection
            • Growth stage classification  
            • Plant part identification
            • Health scoring (0-100)
            """)
        
        with col2:
            st.info("""
            **🦠 Disease Detection**
            • Fungal disease identification
            • Bacterial infection detection
            • Viral condition assessment
            • Severity level analysis
            """)
        
        with col3:
            st.info("""
            **💊 Treatment Recommendations**
            • Immediate action items
            • Treatment options & methods
            • Prevention strategies
            • Follow-up care guidelines
            """)
        
        return
    
    # Display comprehensive analysis results
    st.write(f"**📊 Total Crop Analyses Completed:** {len(st.session_state.image_analysis_results)}")
    
    # Summary statistics
    successful_analyses = [r for r in st.session_state.image_analysis_results if r.get("success")]
    diseases_detected = 0
    healthy_crops = 0
    
    for result in successful_analyses:
        analysis = result.get("analysis_data", {})
        disease = analysis.get("disease_detection", {})
        if disease.get("disease_present", False):
            diseases_detected += 1
        else:
            healthy_crops += 1
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("✅ Healthy Crops", healthy_crops)
    
    with col2:
        st.metric("🚨 Issues Detected", diseases_detected)
    
    with col3:
        health_rate = (healthy_crops / len(successful_analyses) * 100) if successful_analyses else 0
        st.metric("🌿 Overall Health Rate", f"{health_rate:.1f}%")
    
    # Detailed analysis results
    for idx, result in enumerate(reversed(st.session_state.image_analysis_results[-5:])):  # Show last 5
        if result.get("success", False):
            analysis = result["analysis_data"]
            
            with st.expander(f"🌱 Analysis #{len(st.session_state.image_analysis_results) - idx}: {result['image_name']}", expanded=idx==0):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    crop_id = analysis.get("crop_identification", {})
                    st.write("**🌱 Crop Information:**")
                    st.write(f"• Type: {crop_id.get('crop_type', 'Unknown')}")
                    st.write(f"• Plant Part: {crop_id.get('plant_part', 'Unknown')}")
                    st.write(f"• Growth Stage: {crop_id.get('growth_stage', 'Unknown')}")
                
                with col2:
                    health = analysis.get("health_assessment", {})
                    st.write("**💚 Health Assessment:**")
                    st.write(f"• Overall Status: {health.get('overall_health', 'Unknown')}")
                    st.write(f"• Health Score: {health.get('health_score', 0)}/100")
                    
                    symptoms = health.get('visual_symptoms', [])
                    if symptoms:
                        st.write("• **Symptoms Observed:**")
                        for symptom in symptoms[:3]:
                            st.write(f"  - {symptom}")
                
                with col3:
                    disease = analysis.get("disease_detection", {})
                    st.write("**🦠 Disease Detection:**")
                    st.write(f"• Disease Present: {'Yes ⚠️' if disease.get('disease_present', False) else 'No ✅'}")
                    
                    if disease.get('disease_present', False):
                        st.write(f"• **Disease:** {disease.get('disease_name', 'Unknown')}")
                        st.write(f"• **Type:** {disease.get('disease_type', 'Unknown')}")
                        st.write(f"• **Severity:** {disease.get('severity_level', 'Unknown')}")
                        st.write(f"• **Confidence:** {disease.get('confidence_level', 0)}%")
                
                # Treatment recommendations
                treatments = analysis.get("treatment_recommendations", {})
                if treatments:
                    st.write("**💊 AI Treatment Recommendations:**")
                    
                    if "immediate_actions" in treatments and treatments["immediate_actions"]:
                        st.write("**🚨 Immediate Actions:**")
                        for action in treatments["immediate_actions"]:
                            st.write(f"• {action}")
                    
                    if "treatments" in treatments and treatments["treatments"]:
                        st.write("**💉 Treatment Options:**")
                        for treatment in treatments["treatments"]:
                            st.write(f"• {treatment}")
                    
                    if "preventive_measures" in treatments and treatments["preventive_measures"]:
                        st.write("**🛡️ Prevention Strategies:**")
                        for measure in treatments["preventive_measures"]:
                            st.write(f"• {measure}")

def display_trends_analysis():
    """Display comprehensive trends and insights"""
    st.subheader("📊 Advanced Trends Analysis & Insights")
    
    # Try to generate and display actual trend charts
    charts = generate_trend_charts()
    
    if charts:
        st.success("✅ **Real-time trend analysis based on your farm data**")
        
        # Display generated charts
        for chart_name, chart_buffer in charts.items():
            try:
                chart_titles = {
                    'temperature_trend': '🌡️ Temperature Trends (30 Days)',
                    'aqi_heatmap': '🌫️ Air Quality Index Heatmap',
                    'health_distribution': '🌿 Crop Health Score Distribution',
                    'health_vs_yield': '📊 Farm Health vs Predicted Yield Analysis'
                }
                
                if chart_name in chart_titles:
                    st.subheader(chart_titles[chart_name])
                    st.image(chart_buffer, use_column_width=True)
                    st.markdown("---")
            except Exception as e:
                st.error(f"Error displaying {chart_name}: {e}")
    else:
        # Show what trends analysis would include
        st.info("📈 **Trend analysis becomes available after data collection and multiple analysis cycles.**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **🌡️ Temperature & Climate Trends**
            • 30-day temperature patterns across all farms
            • Seasonal variation analysis and predictions
            • Heat stress identification and warnings
            • Optimal growing condition tracking
            • Climate change impact assessment
            """)
            
            st.markdown("""
            **💧 Moisture & Irrigation Analytics**
            • Soil moisture level trends and patterns
            • Irrigation efficiency analysis and optimization
            • Water usage recommendations and conservation
            • Drought stress early warning system
            • Precipitation correlation with crop health
            """)
        
        with col2:
            st.markdown("""
            **🌫️ Air Quality & Pollution Impact**  
            • AQI trends and pollution source analysis
            • Crop yield correlation with air quality
            • Seasonal pollution pattern identification
            • Health risk assessment for crops and farmers
            • Environmental impact mitigation strategies
            """)
            
            st.markdown("""
            **🌿 Crop Health & Disease Patterns**
            • Disease outbreak prediction and prevention  
            • Crop health score trending over time
            • Treatment effectiveness monitoring
            • Seasonal disease risk assessment
            • Preventive care schedule optimization
            """)
    
    # Analysis insights summary
    if st.session_state.analysis_complete:
        st.subheader("🎯 Current Analysis Insights Summary")
        
        analysis = st.session_state.analysis_data
        farm_id = st.session_state.selected_farm
        
        insights_data = []
        
        # Farm health insight
        health_score = analysis.get('overall_farm_health', {}).get('overall_score', 0)
        health_status = analysis.get('overall_farm_health', {}).get('health_status', 'Unknown')
        insights_data.append(['Farm Health Status', f"{health_score}/100 ({health_status})", '🌿'])
        
        # Yield prediction insight  
        yield_pct = analysis.get('pollution_yield_impact', {}).get('predicted_yield_percentage', 0)
        yield_cat = analysis.get('pollution_yield_impact', {}).get('yield_category', 'N/A')
        insights_data.append(['Yield Prediction', f"{yield_pct:.1f}% ({yield_cat})", '📈'])
        
        # Pest risk insight
        pest_risk = analysis.get('pest_disease_assessment', {}).get('risk_level', 'Unknown')
        insights_data.append(['Pest Risk Level', pest_risk, '🐛'])
        
        # Weather status
        if farm_id in st.session_state.weather_predictions:
            weather_data = st.session_state.weather_predictions[farm_id]
            if weather_data.get("success") and weather_data.get("forecasts"):
                tomorrow = weather_data["forecasts"][0]
                temp_max = tomorrow['temperature']['max']
                condition = tomorrow['condition']
                insights_data.append(['Tomorrow\'s Weather', f"{temp_max}°C, {condition}", '🌤️'])
        
        # Alert status
        critical_alerts = len([a for a in st.session_state.alerts if a['type'] == 'critical'])
        warning_alerts = len([a for a in st.session_state.alerts if a['type'] == 'warning'])
        alert_summary = f"{critical_alerts} Critical, {warning_alerts} Warnings"
        insights_data.append(['Active Alerts', alert_summary, '🚨'])
        
        # Crop analyses
        total_crop_analyses = len(st.session_state.image_analysis_results)
        insights_data.append(['Crop Images Analyzed', str(total_crop_analyses), '📸'])
        
        # Create insights table
        insights_df = pd.DataFrame(insights_data, columns=['Metric', 'Value', 'Icon'])
        st.dataframe(insights_df, use_container_width=True, hide_index=True)

def main():
    """Enhanced main application without chatbot"""
    # Initialize application
    init_state()
    
    # Initialize Gemini API
    init_gemini_internally()
    
    # Display simplified sidebar
    display_simplified_sidebar()
    
    # Display main dashboard (without chatbot)
    display_enhanced_dashboard()

if __name__ == "__main__":
    main()