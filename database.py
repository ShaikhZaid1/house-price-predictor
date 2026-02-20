# database.py - Database Operations for Prediction History

"""
This module handles all database operations:
- Creating the database and tables
- Saving predictions
- Retrieving prediction history
- Getting statistics
"""

import sqlite3
import pandas as pd
from datetime import datetime
import os

class PredictionDatabase:
    """
    Manages SQLite database for storing house price predictions.
    """
    
    def __init__(self, db_path='data/predictions.db'):
        """
        Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file
        """
        # Create data directory if it doesn't exist
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        self.db_path = db_path
        self.create_table()
    
    def get_connection(self):
        """Get database connection"""
        return sqlite3.connect(self.db_path)
    
    def create_table(self):
        """
        Create predictions table if it doesn't exist.
        
        Table structure:
        - id: Unique identifier (auto-increment)
        - bedrooms: Number of bedrooms
        - bathrooms: Number of bathrooms
        - sqft: Square footage
        - age: Age of house in years
        - location: Urban/Suburban/Rural
        - condition: Excellent/Good/Fair/Poor
        - predicted_price: ML model's prediction
        - timestamp: When prediction was made
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bedrooms INTEGER NOT NULL,
                bathrooms INTEGER NOT NULL,
                sqft INTEGER NOT NULL,
                age INTEGER NOT NULL,
                location TEXT NOT NULL,
                condition TEXT NOT NULL,
                predicted_price REAL NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def save_prediction(self, bedrooms, bathrooms, sqft, age, location, condition, predicted_price):
        """
        Save a prediction to the database.
        
        Args:
            bedrooms: Number of bedrooms
            bathrooms: Number of bathrooms
            sqft: Square footage
            age: Age in years
            location: Location type
            condition: House condition
            predicted_price: Predicted price
            
        Returns:
            int: ID of inserted record
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO predictions 
            (bedrooms, bathrooms, sqft, age, location, condition, predicted_price)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (bedrooms, bathrooms, sqft, age, location, condition, predicted_price))
        
        prediction_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return prediction_id
    
    def get_all_predictions(self, limit=None):
        """
        Get all predictions from database.
        
        Args:
            limit: Maximum number of records to return (None = all)
            
        Returns:
            pandas.DataFrame: Predictions data
        """
        conn = self.get_connection()
        
        query = 'SELECT * FROM predictions ORDER BY timestamp DESC'
        if limit:
            query += f' LIMIT {limit}'
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        return df
    
    def get_recent_predictions(self, n=10):
        """
        Get most recent predictions.
        
        Args:
            n: Number of predictions to return
            
        Returns:
            pandas.DataFrame: Recent predictions
        """
        return self.get_all_predictions(limit=n)
    
    def get_statistics(self):
        """
        Get summary statistics from database.
        
        Returns:
            dict: Statistics including count, average, min, max prices
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Get count
        cursor.execute('SELECT COUNT(*) FROM predictions')
        count = cursor.fetchone()[0]
        
        if count == 0:
            conn.close()
            return {
                'count': 0,
                'avg_price': 0,
                'min_price': 0,
                'max_price': 0
            }
        
        # Get price statistics
        cursor.execute('''
            SELECT 
                AVG(predicted_price) as avg_price,
                MIN(predicted_price) as min_price,
                MAX(predicted_price) as max_price
            FROM predictions
        ''')
        
        row = cursor.fetchone()
        conn.close()
        
        return {
            'count': count,
            'avg_price': row[0],
            'min_price': row[1],
            'max_price': row[2]
        }
    
    def get_predictions_by_location(self):
        """
        Get average price by location.
        
        Returns:
            pandas.DataFrame: Average price for each location
        """
        conn = self.get_connection()
        
        df = pd.read_sql_query('''
            SELECT 
                location,
                COUNT(*) as count,
                AVG(predicted_price) as avg_price,
                MIN(predicted_price) as min_price,
                MAX(predicted_price) as max_price
            FROM predictions
            GROUP BY location
            ORDER BY avg_price DESC
        ''', conn)
        
        conn.close()
        return df
    
    def get_price_distribution(self):
        """
        Get price distribution data for visualization.
        
        Returns:
            pandas.DataFrame: Price distribution
        """
        conn = self.get_connection()
        
        df = pd.read_sql_query('''
            SELECT predicted_price
            FROM predictions
            ORDER BY predicted_price
        ''', conn)
        
        conn.close()
        return df
    
    def delete_all_predictions(self):
        """
        Delete all predictions from database.
        Use with caution!
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM predictions')
        deleted = cursor.rowcount
        
        conn.commit()
        conn.close()
        
        return deleted
    
    def get_prediction_by_id(self, prediction_id):
        """
        Get a specific prediction by ID.
        
        Args:
            prediction_id: ID of prediction
            
        Returns:
            dict: Prediction data or None if not found
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM predictions WHERE id = ?', (prediction_id,))
        row = cursor.fetchone()
        
        conn.close()
        
        if row:
            columns = ['id', 'bedrooms', 'bathrooms', 'sqft', 'age', 
                      'location', 'condition', 'predicted_price', 'timestamp']
            return dict(zip(columns, row))
        return None


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("TESTING DATABASE MODULE")
    print("=" * 60)
    
    # Create database instance
    db = PredictionDatabase()
    print("\n✅ Database initialized")
    
    # Save some test predictions
    print("\n📝 Saving test predictions...")
    
    test_predictions = [
        (3, 2, 1500, 10, 'Urban', 'Good', 325000),
        (4, 3, 2200, 5, 'Suburban', 'Excellent', 475000),
        (2, 1, 900, 20, 'Rural', 'Fair', 185000),
        (5, 4, 3000, 2, 'Urban', 'Excellent', 650000),
        (3, 2, 1600, 15, 'Suburban', 'Good', 340000),
    ]
    
    for pred in test_predictions:
        pred_id = db.save_prediction(*pred)
        print(f"   Saved prediction ID: {pred_id}")
    
    # Get statistics
    print("\n📊 Database Statistics:")
    stats = db.get_statistics()
    print(f"   Total predictions: {stats['count']}")
    print(f"   Average price: ${stats['avg_price']:,.0f}")
    print(f"   Price range: ${stats['min_price']:,.0f} - ${stats['max_price']:,.0f}")
    
    # Get recent predictions
    print("\n📋 Recent Predictions:")
    recent = db.get_recent_predictions(3)
    print(recent[['bedrooms', 'bathrooms', 'sqft', 'location', 'predicted_price']].to_string(index=False))
    
    # Get predictions by location
    print("\n🗺️ Average Price by Location:")
    by_location = db.get_predictions_by_location()
    print(by_location.to_string(index=False))
    
    print("\n" + "=" * 60)
    print("DATABASE TEST COMPLETE! ✅")
    print("=" * 60)
